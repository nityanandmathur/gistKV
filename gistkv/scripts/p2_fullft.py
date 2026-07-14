"""P2 point 3/4: FULL fine-tune of the backbone with the sink+window+gist cache.

Instead of a low-rank LoRA correction (which over-relies) or a frozen backbone (gate-only,
caps at 79%), fine-tune ALL backbone weights to work with the bounded cache — the tractable
version of 'architecture co-training'. Teacher targets = the ORIGINAL model's full-attention
conditioning, PRECOMPUTED before any weight update (so the target doesn't drift as we train).
Train on DAgger (student-generated, drifted) audio for free-running robustness. fp32 loss.

Usage: python p2_fullft.py --window 256 --steps 1500 --lr 2e-5 --train_manifest dtrain
"""
import os, sys, argparse, time
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
import torch
from torch.utils.data import DataLoader
from huggingface_hub import snapshot_download
from voxcpm.model.voxcpm import VoxCPMModel
from voxcpm.training.data import HFVoxCPMDataset, BatchProcessor
from gistkv.src.train.windowed_mask import conditioning_forward
from gistkv.src.train.gist_attn import install_gist_attn, set_gist, build_gist_masks, gist_gate_params
from gistkv.scripts.p2_distill_gist import prep, rel_metrics

DATA = "/root/gistKV/gistkv/data/p2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=2e-5)          # low lr for full-ft
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--train_manifest", default="dtrain")      # DAgger (drifted) audio
    ap.add_argument("--val_manifest", default="lval")
    ap.add_argument("--out", default=f"{DATA}/fullft.pt")
    args = ap.parse_args()

    path = snapshot_download("openbmb/VoxCPM-0.5B")
    # lora_config=None + training=True -> ALL backbone weights trainable (audio_vae frozen)
    m = VoxCPMModel.from_local(path, optimize=False, training=True, lora_config=None, device="cuda").to("cuda")
    m.train(); install_gist_attn(m.base_lm, m.residual_lm)
    gate = gist_gate_params(m.base_lm, m.residual_lm)
    ntrain = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"[fullft] trainable params={ntrain/1e6:.1f}M (full backbone + gist gate)", flush=True)

    sr = m.audio_vae.sample_rate
    train_ds = prep(f"{DATA}/{args.train_manifest}.jsonl", m.text_tokenizer, sr)
    val_ds = prep(f"{DATA}/{args.val_manifest}.jsonl", m.text_tokenizer, sr)
    bp = BatchProcessor(config=m.config, audio_vae=m.audio_vae, dataset_cnt=1, device="cuda")
    col = HFVoxCPMDataset.collate_fn
    tl = DataLoader(HFVoxCPMDataset(train_ds), batch_size=1, shuffle=False, collate_fn=col, drop_last=True)
    vl = DataLoader(HFVoxCPMDataset(val_ds), batch_size=1, shuffle=False, collate_fn=col)

    # ---- PRECOMPUTE teacher targets with the ORIGINAL weights (full attention), before training ----
    def batches(loader):
        for b in loader:
            yield bp(b)
    print("[fullft] precomputing frozen teacher targets (original weights, full attention)...", flush=True)
    train_p = [dict(tt=p["text_tokens"], tm=p["text_mask"], af=p["audio_feats"], am=p["audio_mask"], lm=p["loss_mask"]) for p in batches(tl)]
    val_p = [dict(tt=p["text_tokens"], tm=p["text_mask"], af=p["audio_feats"], am=p["audio_mask"], lm=p["loss_mask"]) for p in batches(vl)]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        set_gist(False, None, None, m.base_lm, m.residual_lm)
        for p in train_p + val_p:
            p["target"] = conditioning_forward(m, p["tt"], p["tm"], p["af"], p["am"]).detach().float().cpu()
    print(f"[fullft] cached {len(train_p)} train + {len(val_p)} val targets", flush=True)

    params = gate + [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    def student(p):
        win, decay = build_gist_masks(p["tm"], args.window)
        set_gist(True, win, decay, m.base_lm, m.residual_lm)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return conditioning_forward(m, p["tt"], p["tm"], p["af"], p["am"])

    def run_val():
        m.eval(); rt = 0.0
        with torch.no_grad():
            for p in val_p:
                dw = student(p).float(); _, t = rel_metrics(dw, p["target"].cuda(), p["lm"]); rt += t
        m.train(); return rt / max(len(val_p), 1)

    print(f"[fullft] baseline held-out tail relMSE={run_val():.4f}", flush=True)
    step = 0; t0 = time.time(); opt.zero_grad(); i = 0
    while step < args.steps:
        p = train_p[i % len(train_p)]; i += 1
        dw = student(p)
        d = (dw.float() - p["target"].cuda()).pow(2).mean(-1); mk = p["lm"].float()
        loss = (d * mk).sum() / mk.sum().clamp(min=1) / args.accum
        loss.backward()
        if (step + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
        if step % 100 == 0:
            print(f"[fullft] step {step}/{args.steps} mse={loss.item()*args.accum:.4f} ({(time.time()-t0)/max(step,1):.2f}s/step)", flush=True)
        step += 1

    print(f"[fullft] FINAL held-out tail relMSE={run_val():.4f}", flush=True)
    # save the fine-tuned backbone weights + gate (for eval)
    sd = {k: v.detach().cpu() for k, v in m.state_dict().items() if "audio_vae" not in k}
    torch.save({"model": sd, "gate": [g.detach().cpu() for g in gate]}, args.out)
    print(f"[fullft] saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
