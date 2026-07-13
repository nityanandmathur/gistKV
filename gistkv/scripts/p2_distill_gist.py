"""P2 rung2 generalization: train the gist (gate + LoRA) on a long-form corpus to match
the full-attention teacher's dit_hidden, and measure gap closure on HELD-OUT examples
(not just overfit). If the tail relMSE drops on held-out -> the gist generalizes ->
build the decode path + WER. fp32 loss; only gate + LoRA train.

Usage: python p2_distill_gist.py --window 256 --steps 1200
"""
import os, sys, json, argparse, time, glob
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from huggingface_hub import snapshot_download
from voxcpm.model.voxcpm import VoxCPMModel, LoRAConfig
from voxcpm.training.data import HFVoxCPMDataset, BatchProcessor, load_audio_text_datasets
from gistkv.src.train.windowed_mask import conditioning_forward
from gistkv.src.train.gist_attn import install_gist_attn, set_gist, build_gist_masks, gist_gate_params

DATA = "/root/gistKV/gistkv/data/p2"


def prep(manifest, tok, sr):
    ds, _ = load_audio_text_datasets(train_manifest=manifest, val_manifest=None, sample_rate=sr)
    return ds.map(lambda b: {"text_ids": [tok(t) for t in b["text"]]}, batched=True, remove_columns=["text"])


def dit_pair(m, W, gamma, tt, tm, af, am, grad, noise=0.0):
    # Teacher = full attention on CLEAN feats (the correct trajectory).
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        set_gist(False, None, None, m.base_lm, m.residual_lm)
        dfull = conditioning_forward(m, tt, tm, af, am)
    # Student = gist on NOISED feats (exposure-bias fix: simulate its own drift, still
    # required to reproduce the clean-teacher conditioning). Noise scaled to feat std.
    af_s = af
    if noise > 0.0:
        af_s = af + noise * af.std() * torch.randn_like(af)
    win, decay = build_gist_masks(tm, W, gamma)
    set_gist(True, win, decay, m.base_lm, m.residual_lm)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
        dwin = conditioning_forward(m, tt, tm, af_s, am)
    return dwin, dfull


def rel_metrics(dw, dfull, lm):
    lmf = lm.float()[0]; aud = lmf > 0
    idx = torch.arange(dfull.shape[1], device=dfull.device)[aud]
    mse = (dw[0].float() - dfull[0].float()).pow(2).mean(-1); var = dfull[0].float().var(-1).clamp(min=1e-9)
    rel = mse / var
    order = idx[idx.argsort()]; tail = order[int(0.75 * order.numel()):]
    return rel[idx].mean().item(), rel[tail].mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--gate_only", type=int, default=0)
    ap.add_argument("--train_manifest", default="ltrain")
    ap.add_argument("--val_manifest", default="lval")
    ap.add_argument("--init", default="")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--out", default=f"{DATA}/gist_W256.pt")
    args = ap.parse_args()

    path = snapshot_download("openbmb/VoxCPM-0.5B")
    lora = LoRAConfig(enable_lm=True, enable_dit=False, enable_proj=False,
                      target_modules_lm=["q_proj", "k_proj", "v_proj", "o_proj"], r=args.lora_r, alpha=2*args.lora_r, dropout=0.0)
    m = VoxCPMModel.from_local(path, optimize=False, training=True, lora_config=lora, device="cuda").to("cuda")
    m.train(); install_gist_attn(m.base_lm, m.residual_lm)
    if args.gate_only:
        for n, p in m.named_parameters():
            if "lora" in n: p.requires_grad_(False)        # freeze LoRA only (stays 0); keep gate trainable
    gate = gist_gate_params(m.base_lm, m.residual_lm)
    if args.init and os.path.exists(args.init):
        ck = torch.load(args.init, map_location="cuda")
        m.load_state_dict({k: v.to(next(m.parameters()).dtype) for k, v in ck["lora"].items()}, strict=False)
        for g, sv in zip(gate, ck["gate"]): g.data.copy_(sv.to(g.device, g.dtype))
        print(f"[gist] warm-started from {args.init}", flush=True)
    sr = m.audio_vae.sample_rate

    train_ds = prep(f"{DATA}/{args.train_manifest}.jsonl", m.text_tokenizer, sr)
    val_ds = prep(f"{DATA}/{args.val_manifest}.jsonl", m.text_tokenizer, sr)
    bp = BatchProcessor(config=m.config, audio_vae=m.audio_vae, dataset_cnt=1, device="cuda")
    col = HFVoxCPMDataset.collate_fn
    tl = DataLoader(HFVoxCPMDataset(train_ds), batch_size=1, shuffle=True, collate_fn=col, drop_last=True)
    vl = DataLoader(HFVoxCPMDataset(val_ds), batch_size=1, shuffle=False, collate_fn=col)

    params = gate + [p for p in m.parameters() if p.requires_grad]
    print(f"[gist] noise={args.noise}", flush=True)
    print(f"[gist] gate params={sum(p.numel() for p in gate)/1e3:.0f}K + LoRA={sum(p.numel() for p in m.parameters() if p.requires_grad)/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    def run_val():
        m.eval(); ro = rt = 0.0; n = 0
        for b in vl:
            p = bp(b)
            dw, df = dit_pair(m, args.window, args.gamma, p["text_tokens"], p["text_mask"], p["audio_feats"], p["audio_mask"], grad=False)
            a, t = rel_metrics(dw, df, p["loss_mask"]); ro += a; rt += t; n += 1
        m.train(); return ro / max(n, 1), rt / max(n, 1)

    b_all, b_tail = run_val()
    print(f"[gist] baseline HELD-OUT relMSE={b_all:.4f} tail={b_tail:.4f}", flush=True)

    step = 0; t0 = time.time(); opt.zero_grad(); it = iter(tl)
    while step < args.steps:
        try: b = next(it)
        except StopIteration: it = iter(tl); b = next(it)
        p = bp(b)
        dw, df = dit_pair(m, args.window, args.gamma, p["text_tokens"], p["text_mask"], p["audio_feats"], p["audio_mask"], grad=True, noise=args.noise)
        d = (dw.float() - df.float()).pow(2).mean(-1); mk = p["loss_mask"].float()
        loss = (d * mk).sum() / mk.sum().clamp(min=1) / args.accum
        loss.backward()
        if (step + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
        if step % 100 == 0:
            print(f"[gist] step {step}/{args.steps} mse={loss.item()*args.accum:.4f} ({(time.time()-t0)/max(step,1):.2f}s/step)", flush=True)
        step += 1

    f_all, f_tail = run_val()
    print(f"[gist] FINAL HELD-OUT relMSE={f_all:.4f} tail={f_tail:.4f}  "
          f"(baseline {b_all:.4f}/{b_tail:.4f}; tail {100*(1-f_tail/b_tail):.0f}% closed)", flush=True)
    torch.save({"lora": {k: v for k, v in m.get_lora_state_dict().items()},
                "gate": [g.detach().cpu() for g in gate]}, args.out)
    print(f"[gist] saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
