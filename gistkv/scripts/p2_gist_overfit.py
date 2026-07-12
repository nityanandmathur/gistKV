"""Capacity check for the gist: can training the gist read (gate + LoRA) close the
deep-eviction conditioning gap on ONE long example? If relMSE(tail) 0.14 -> ~0, the
outer-product gist is expressive enough to recover the evicted info -> scale up.
If it can't even overfit one example, the mechanism is too weak -> redesign.
"""
import os, sys, json
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
import numpy as np, torch, torch.nn.functional as F
from huggingface_hub import snapshot_download
from voxcpm.model.voxcpm import VoxCPMModel, LoRAConfig
from voxcpm.training.data import HFVoxCPMDataset, BatchProcessor
from gistkv.src.train.windowed_mask import conditioning_forward
from gistkv.src.train.gist_attn import install_gist_attn, set_gist, build_gist_masks, gist_gate_params

DATA = "/root/gistKV/gistkv/data"
W = int(os.environ.get("GISTW", "256"))
STEPS = int(os.environ.get("STEPS", "300"))


def rel_tail(dw, dfull, lm):
    lmf = lm.float()[0]; aud = lmf > 0
    idx = torch.arange(dfull.shape[1], device=dfull.device)[aud]
    mse = (dw[0] - dfull[0]).pow(2).mean(-1); var = dfull[0].var(-1).clamp(min=1e-9)
    rel = (mse / var)
    order = idx[idx.argsort()]; n = order.numel()
    tail = order[int(0.75 * n):]
    return rel[idx].mean().item(), rel[tail].mean().item()


def main():
    path = snapshot_download("openbmb/VoxCPM-0.5B")
    lora = LoRAConfig(enable_lm=True, enable_dit=False, enable_proj=False,
                      target_modules_lm=["q_proj", "k_proj", "v_proj", "o_proj"], r=16, alpha=32, dropout=0.0)
    m = VoxCPMModel.from_local(path, optimize=False, training=True, lora_config=lora, device="cuda").to("cuda")
    m.train()
    install_gist_attn(m.base_lm, m.residual_lm)

    sr = m.audio_vae.sample_rate
    import datasets
    text = json.loads(open(f"{DATA}/long_set.jsonl").readline())["text"]
    hf = datasets.Dataset.from_list([{"text": text, "audio": f"{DATA}/p2/gap_long.wav"}]).cast_column("audio", datasets.Audio(sampling_rate=sr))
    hf = hf.map(lambda b: {"text_ids": [m.text_tokenizer(t) for t in b["text"]]}, batched=True, remove_columns=["text"])
    bp = BatchProcessor(config=m.config, audio_vae=m.audio_vae, dataset_cnt=1, device="cuda")
    from torch.utils.data import DataLoader
    batch = next(iter(DataLoader(HFVoxCPMDataset(hf), batch_size=1, collate_fn=HFVoxCPMDataset.collate_fn)))
    p = bp(batch)
    tt, tm, af, am, lm = p["text_tokens"], p["text_mask"], p["audio_feats"], p["audio_mask"], p["loss_mask"]
    win, decay = build_gist_masks(tm, W, gamma=1.0)

    def student():
        set_gist(True, win, decay, m.base_lm, m.residual_lm)
        return conditioning_forward(m, tt, tm, af, am)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        set_gist(False, None, None, m.base_lm, m.residual_lm)
        dfull = conditioning_forward(m, tt, tm, af, am).float()
        d0 = student().float()
    r0, rt0 = rel_tail(d0, dfull, lm)
    print(f"[overfit] W={W}  audio positions={int((lm>0).sum())}", flush=True)
    print(f"[overfit] baseline (gate=0, == windowed): relMSE={r0:.4f} tail={rt0:.4f}", flush=True)

    params = gist_gate_params(m.base_lm, m.residual_lm) + [pp for pp in m.parameters() if pp.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0)
    for s in range(STEPS):
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            dw = student()
        d = (dw.float() - dfull).pow(2).mean(-1); mask = lm.float()
        loss = (d * mask).sum() / mask.sum().clamp(min=1)
        loss.backward(); opt.step()
        if s % 50 == 0:
            print(f"[overfit] step {s} mse={loss.item():.5f}", flush=True)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        d1 = student().float()
    r1, rt1 = rel_tail(d1, dfull, lm)
    print(f"[overfit] FINAL: relMSE={r1:.4f} tail={rt1:.4f}  (baseline relMSE={r0:.4f} tail={rt0:.4f})", flush=True)
    print(f"[overfit] tail gap {rt0:.4f} -> {rt1:.4f} ({100*(1-rt1/rt0):.0f}% closed)  "
          f"{'GIST WORKS' if rt1 < 0.5*rt0 else 'gist insufficient'}", flush=True)


if __name__ == "__main__":
    main()
