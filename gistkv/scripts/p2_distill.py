"""P2 rung1: windowed self-distillation. Teacher = full-attention VoxCPM backbone
(LoRA off, no mask); student = same backbone with LoRA + a W-patch sink+window mask.
Train the LoRA so the student's dit_hidden (DiT conditioning mu) matches the teacher's
on teacher-generated audio. Success => an aggressive window becomes quality-safe.

Only LoRA params train (from_local(training=True) freezes the rest). fp32 loss.
Usage: python p2_distill.py --window 256 --steps 800
"""
import os, sys, json, argparse, time
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from huggingface_hub import snapshot_download
from voxcpm.model.voxcpm import VoxCPMModel, LoRAConfig
from voxcpm.training.data import HFVoxCPMDataset, BatchProcessor, load_audio_text_datasets
from gistkv.src.train.windowed_mask import (
    install_windowed_attn, set_window_mask, clear_window_mask,
    build_sink_window_mask, conditioning_forward,
)

DATA = "/root/gistKV/gistkv/data/p2"


def masked_mse(a, b, mask):
    """Mean over feature dim, then masked mean over positions. a,b [B,T,D]; mask [B,T]."""
    d = (a.float() - b.float()).pow(2).mean(-1)              # [B,T]
    m = mask.float()
    return (d * m).sum() / m.sum().clamp(min=1.0)


def prep_dataset(manifest, tok, sr):
    ds, _ = load_audio_text_datasets(train_manifest=manifest, val_manifest=None, sample_rate=sr)
    ds = ds.map(lambda b: {"text_ids": [tok(t) for t in b["text"]]}, batched=True, remove_columns=["text"])
    return ds


def dit_pair(m, W, tt, tm, af, am):
    """Teacher (full) and student (windowed) dit_hidden for one batch."""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        m.set_lora_enabled(False); clear_window_mask(m.base_lm, m.residual_lm)
        dit_full = conditioning_forward(m, tt, tm, af, am)
    m.set_lora_enabled(True)
    mask = build_sink_window_mask(tm, W)
    set_window_mask(mask, m.base_lm, m.residual_lm)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        dit_win = conditioning_forward(m, tt, tm, af, am)
    return dit_win, dit_full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--out", default=f"{DATA}/lora_W256.pt")
    args = ap.parse_args()

    path = snapshot_download("openbmb/VoxCPM-0.5B")
    lora = LoRAConfig(enable_lm=True, enable_dit=False, enable_proj=False,
                      target_modules_lm=["q_proj", "k_proj", "v_proj", "o_proj"],
                      r=args.r, alpha=args.alpha, dropout=0.0)
    m = VoxCPMModel.from_local(path, optimize=False, training=True, lora_config=lora, device="cuda")
    m = m.to("cuda")   # training mode skips the device move; feat_encoder etc. otherwise stay on CPU
    m.train()
    install_windowed_attn(m.base_lm, m.residual_lm)
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"[distill] trainable(LoRA) params={n_train/1e6:.2f}M  window={args.window}", flush=True)

    sr = m.audio_vae.sample_rate
    train_ds = prep_dataset(f"{DATA}/train.jsonl", m.text_tokenizer, sr)
    val_ds = prep_dataset(f"{DATA}/val.jsonl", m.text_tokenizer, sr)
    bp = BatchProcessor(config=m.config, audio_vae=m.audio_vae, dataset_cnt=1, device="cuda")
    collate = HFVoxCPMDataset.collate_fn
    train_loader = DataLoader(HFVoxCPMDataset(train_ds), batch_size=1, shuffle=True, collate_fn=collate, drop_last=True)
    val_loader = DataLoader(HFVoxCPMDataset(val_ds), batch_size=1, shuffle=False, collate_fn=collate)

    opt = torch.optim.AdamW((p for p in m.parameters() if p.requires_grad), lr=args.lr, weight_decay=0.0)

    def run_val():
        m.eval(); tot = 0.0; totrel = 0.0; totcos = 0.0; n = 0
        with torch.no_grad():
            for batch in val_loader:
                p = bp(batch)
                dw, dfull = dit_pair(m, args.window, p["text_tokens"], p["text_mask"], p["audio_feats"], p["audio_mask"])
                lm = p["loss_mask"].float()
                mse = masked_mse(dw, dfull, p["loss_mask"]).item()
                var = (dfull.float().var(-1) * lm).sum() / lm.sum().clamp(min=1)   # target scale
                cos = (F.cosine_similarity(dw.float(), dfull.float(), dim=-1) * lm).sum() / lm.sum().clamp(min=1)
                tot += mse; totrel += mse / max(var.item(), 1e-9); totcos += cos.item(); n += 1
        m.train()
        n = max(n, 1)
        return tot / n, totrel / n, totcos / n

    # baseline: training-free windowed MSE (LoRA at init = ~0 effect) vs full
    base_val, base_rel, base_cos = run_val()
    print(f"[distill] baseline (untrained windowed vs full): MSE={base_val:.4f} relMSE={base_rel:.3f} cos={base_cos:.4f}", flush=True)

    step = 0; t0 = time.time(); opt.zero_grad()
    it = iter(train_loader)
    while step < args.steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader); batch = next(it)
        p = bp(batch)
        dw, dfull = dit_pair(m, args.window, p["text_tokens"], p["text_mask"], p["audio_feats"], p["audio_mask"])
        loss = masked_mse(dw, dfull, p["loss_mask"]) / args.accum
        loss.backward()
        if (step + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_((pp for pp in m.parameters() if pp.requires_grad), 1.0)
            opt.step(); opt.zero_grad()
        if step % 50 == 0:
            print(f"[distill] step {step}/{args.steps} train_mse={loss.item()*args.accum:.4f} "
                  f"({(time.time()-t0)/max(step,1):.2f}s/step)", flush=True)
        step += 1

    final_val, final_rel, final_cos = run_val()
    print(f"[distill] FINAL (trained windowed vs full): MSE={final_val:.4f} relMSE={final_rel:.3f} cos={final_cos:.4f}", flush=True)
    print(f"[distill] relMSE {base_rel:.3f}->{final_rel:.3f} ({100*(1-final_rel/base_rel):.1f}% reduction), "
          f"cos {base_cos:.4f}->{final_cos:.4f}", flush=True)
    torch.save(m.get_lora_state_dict(), args.out)
    print(f"[distill] saved LoRA -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
