"""Diagnostic: is the windowed-vs-full dit_hidden gap tiny everywhere (=> teacher-forced
distillation has nothing to fix, the WER break is pure free-running compounding), or does
it grow with eviction depth on long-form (=> real per-step signal to distill)?

Teacher-force on a long teacher-generated example; report windowed(W)-vs-full relMSE and
cosine, binned by position (early = pre-eviction, late = deep eviction)."""
import os, sys, json
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
import numpy as np, torch, torch.nn.functional as F
from voxcpm import VoxCPM
from voxcpm.training.data import HFVoxCPMDataset, BatchProcessor, load_audio_text_datasets
from gistkv.src.train.windowed_mask import install_windowed_attn, set_window_mask, clear_window_mask, build_sink_window_mask, conditioning_forward

DATA = "/root/gistKV/gistkv/data"
W = int(os.environ.get("GAPW", "256"))


def main():
    vox = VoxCPM.from_pretrained("openbmb/VoxCPM-0.5B", load_denoiser=False, optimize=False, device="cuda")
    m = vox.tts_model; m.eval()
    install_windowed_attn(m.base_lm, m.residual_lm)
    sr = m.audio_vae.sample_rate

    # long teacher-generated example
    text = json.loads(open(f"{DATA}/long_set.jsonl").readline())["text"]
    wpath = f"{DATA}/p2/gap_long.wav"
    if not os.path.exists(wpath):
        import soundfile as sf
        dt = next(m.base_lm.parameters()).dtype
        m.base_lm.setup_cache(1, 4300, "cuda", dt); m.residual_lm.setup_cache(1, 4300, "cuda", dt)
        wav = np.asarray(vox.generate(text=text, cfg_value=2.0, inference_timesteps=10, normalize=True, max_len=4096), dtype=np.float32)
        sf.write(wpath, wav, sr); print(f"gen long wav dur={len(wav)/sr:.0f}s", flush=True)

    _, _ = None, None
    ds, _ = load_audio_text_datasets(train_manifest=None, val_manifest=None, sample_rate=sr) if False else (None, None)
    # build one batch via the packer
    import datasets
    hf = datasets.Dataset.from_list([{"text": text, "audio": wpath}]).cast_column("audio", datasets.Audio(sampling_rate=sr))
    hf = hf.map(lambda b: {"text_ids": [m.text_tokenizer(t) for t in b["text"]]}, batched=True, remove_columns=["text"])
    bp = BatchProcessor(config=m.config, audio_vae=m.audio_vae, dataset_cnt=1, device="cuda")
    from torch.utils.data import DataLoader
    batch = next(iter(DataLoader(HFVoxCPMDataset(hf), batch_size=1, collate_fn=HFVoxCPMDataset.collate_fn)))
    p = bp(batch)
    tt, tm, af, am, lm = p["text_tokens"], p["text_mask"], p["audio_feats"], p["audio_mask"], p["loss_mask"]

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        clear_window_mask(m.base_lm, m.residual_lm)
        dfull = conditioning_forward(m, tt, tm, af, am).float()
        set_window_mask(build_sink_window_mask(tm, W), m.base_lm, m.residual_lm)
        dwin = conditioning_forward(m, tt, tm, af, am).float()
        clear_window_mask(m.base_lm, m.residual_lm)

    lmf = lm.float()[0]                     # [T]
    cos = F.cosine_similarity(dwin[0], dfull[0], dim=-1)   # [T]
    mse = (dwin[0] - dfull[0]).pow(2).mean(-1)             # [T]
    var = dfull[0].var(-1)
    rel = mse / var.clamp(min=1e-9)
    aud = lmf > 0
    idx = torch.arange(dfull.shape[1], device=dfull.device)[aud]
    print(f"[gap] W={W}  audio positions={aud.sum().item()}  (eviction starts ~pos sink+{W})", flush=True)
    # bin audio positions into deciles by order
    order = idx.argsort()
    for name, lo, hi in [("first25%", 0.0, 0.25), ("mid", 0.375, 0.625), ("last25%", 0.75, 1.0)]:
        n = order.numel(); sel = order[int(lo*n):max(int(hi*n), int(lo*n)+1)]
        pi = idx[sel]
        print(f"[gap]   {name:8}: relMSE={rel[pi].mean().item():.4f}  cos={cos[pi].mean().item():.4f}", flush=True)
    print(f"[gap] OVERALL audio: relMSE={rel[aud].mean().item():.4f} cos={cos[aud].mean().item():.4f}", flush=True)


if __name__ == "__main__":
    main()
