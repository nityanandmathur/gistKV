"""P5 · VoxCPM2 gist distillation (gate-only by default).

Port of p2_distill_gist.py to VoxCPM2. The student = sink + window (exact or
server-matching block window) + the query-readable gist; the teacher = the same model
with full attention on the SAME input feats. Loss: MSE between student and teacher
`dit_hidden` (the diffusion head's conditioning) on audio positions. v1's lessons are
the defaults: gate-only (any co-adapted LoRA over-relies on the gist and amplifies
free-running drift), gates initialised to 0 (starts identical to plain windowing).

DAgger round: pass --train_manifest pointing at the GIST model's own generations
(p5_v2_gen.py --arm gist) and --init the previous checkpoint. The teacher target is
then full attention on the student's own trajectory.

Usage:
  python gistkv/scripts/p5_v2_distill_gist.py --window 256 --block_size 256 \
     --train_manifest runs/p5/data/v2_ltrain.jsonl --val_manifest runs/p5/data/v2_lval.jsonl \
     --out runs/p5/ckpt/gist_v2_W256_b256.pt
"""
import argparse
import json
import os
import time

import _paths  # noqa: F401  (sys.path)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_id", default="openbmb/VoxCPM2")
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--block_size", type=int, default=0, help="0 = exact window; 256 = nanovllm block window")
    ap.add_argument("--mode", default="linear", choices=["linear", "landmark"])
    ap.add_argument("--gammas", default="1.0")
    ap.add_argument("--nland", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--gate_only", type=int, default=1)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--max_tokens", type=int, default=4096, help="skip longer packed sequences (OOM guard)")
    ap.add_argument("--grad_ckpt", type=int, default=1)
    ap.add_argument("--train_manifest", required=True)
    ap.add_argument("--val_manifest", required=True)
    ap.add_argument("--init", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    return ap.parse_args()


args = parse()
os.environ["GISTKV_MODE"] = args.mode          # gist_attn reads these at import
os.environ["GISTKV_GAMMAS"] = args.gammas
os.environ["GISTKV_NLAND"] = str(args.nland)

import torch  # noqa: E402
import torch.utils.checkpoint as cp  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from voxcpm.model.voxcpm2 import VoxCPM2Model, LoRAConfig  # noqa: E402
from voxcpm.training.data import HFVoxCPMDataset, BatchProcessor, load_audio_text_datasets  # noqa: E402
from gistkv.src.train.windowed_mask import conditioning_forward_v2  # noqa: E402
from gistkv.src.train.gist_attn import (install_gist_attn, set_gist, build_gist_masks,  # noqa: E402
                                        build_block_gist_masks, gist_gate_params)


def masks(tm):
    if args.block_size:
        return build_block_gist_masks(tm, args.window, args.block_size)
    return build_gist_masks(tm, args.window)


def enable_checkpointing(lm):
    for layer in lm.layers:
        f = layer.forward
        layer.forward = (lambda f: lambda h, pe, c: cp.checkpoint(f, h, pe, c, use_reentrant=False))(f)


def dit_pair(m, p, grad):
    tt, tm, af, am = p["text_tokens"], p["text_mask"], p["audio_feats"], p["audio_mask"]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        set_gist(False, None, None, m.base_lm, m.residual_lm)
        teacher = conditioning_forward_v2(m, tt, tm, af, am)
    win, decay = masks(tm)
    set_gist(True, win, decay, m.base_lm, m.residual_lm)
    with (torch.enable_grad() if grad else torch.no_grad()), torch.autocast("cuda", dtype=torch.bfloat16):
        student = conditioning_forward_v2(m, tt, tm, af, am)
    return student, teacher


def rel_metrics(dw, df, loss_mask):
    aud = loss_mask.float()[0] > 0
    idx = torch.arange(df.shape[1], device=df.device)[aud]
    rel = (dw[0].float() - df[0].float()).pow(2).mean(-1) / df[0].float().var(-1).clamp(min=1e-9)
    tail = idx[int(0.75 * idx.numel()):]
    return rel[idx].mean().item(), rel[tail].mean().item()


def main():
    torch.manual_seed(args.seed)
    path = snapshot_download(args.hf_id)
    lora = None if args.gate_only else LoRAConfig(
        enable_lm=True, enable_dit=False, enable_proj=False,
        target_modules_lm=["q_proj", "k_proj", "v_proj", "o_proj"], r=args.lora_r, alpha=2 * args.lora_r, dropout=0.0)
    m = VoxCPM2Model.from_local(path, optimize=False, training=True, lora_config=lora, device="cuda").to("cuda")
    for n, prm in m.named_parameters():          # freeze everything; gates (and LoRA) are opted in below
        prm.requires_grad_(not args.gate_only and "lora_" in n)
    m.train()
    install_gist_attn(m.base_lm, m.residual_lm)
    gate = gist_gate_params(m.base_lm, m.residual_lm)
    if args.grad_ckpt:
        enable_checkpointing(m.base_lm)
        enable_checkpointing(m.residual_lm)
    if args.init:
        ck = torch.load(args.init, map_location="cuda")
        for g, sv in zip(gate, ck["gate"]):
            g.data.copy_(sv.to(g.device, g.dtype))
        if ck.get("lora"):
            m.load_state_dict({k: v.to(next(m.parameters()).dtype) for k, v in ck["lora"].items()}, strict=False)
        print(f"[v2gist] warm-started from {args.init}", flush=True)

    sr = m.audio_vae.sample_rate          # encoder sample rate (16 kHz); wavs are resampled on load
    tok = m.text_tokenizer

    def prep(manifest):
        ds, _ = load_audio_text_datasets(train_manifest=manifest, val_manifest=None, sample_rate=sr)
        return ds.map(lambda b: {"text_ids": [tok(t) for t in b["text"]]}, batched=True, remove_columns=["text"])

    bp = BatchProcessor(config=m.config, audio_vae=m.audio_vae, dataset_cnt=1, device="cuda")
    col = HFVoxCPMDataset.collate_fn
    tl = DataLoader(HFVoxCPMDataset(prep(args.train_manifest)), batch_size=1, shuffle=True, collate_fn=col, drop_last=True)
    vl = DataLoader(HFVoxCPMDataset(prep(args.val_manifest)), batch_size=1, shuffle=False, collate_fn=col)

    params = gate + [p for p in m.parameters() if p.requires_grad and all(p is not g for g in gate)]
    print(f"[v2gist] W={args.window} block={args.block_size or 'exact'} mode={args.mode} "
          f"gate params={sum(p.numel() for p in gate)/1e3:.0f}K trainable total={sum(p.numel() for p in params)/1e6:.2f}M",
          flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    def run_val():
        m.eval()
        tot = tail = 0.0
        n = 0
        for b in vl:
            p = bp(b)
            dw, df = dit_pair(m, p, grad=False)
            a, t = rel_metrics(dw, df, p["loss_mask"])
            tot, tail, n = tot + a, tail + t, n + 1
        m.train()
        if n == 0:
            raise RuntimeError("empty validation manifest")
        return tot / n, tail / n

    base = run_val()
    print(f"[v2gist] baseline held-out relMSE={base[0]:.4f} tail={base[1]:.4f}", flush=True)
    step = skipped = 0
    t0 = time.time()
    opt.zero_grad()
    it = iter(tl)
    while step < args.steps:
        try:
            b = next(it)
        except StopIteration:
            it = iter(tl)
            b = next(it)
        p = bp(b)
        if p["text_tokens"].shape[1] > args.max_tokens:
            skipped += 1
            if skipped > 10 * args.steps:
                raise RuntimeError("almost every example exceeds --max_tokens")
            continue
        dw, df = dit_pair(m, p, grad=True)
        mk = p["loss_mask"].float()
        loss = ((dw.float() - df.float()).pow(2).mean(-1) * mk).sum() / mk.sum().clamp(min=1) / args.accum
        loss.backward()
        if (step + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
        if step % 100 == 0:
            print(f"[v2gist] step {step}/{args.steps} mse={loss.item() * args.accum:.5f} "
                  f"({(time.time() - t0) / max(step, 1):.2f}s/step, skipped {skipped})", flush=True)
        step += 1

    final = run_val()
    closed = 100 * (1 - final[1] / base[1]) if base[1] > 0 else float("nan")
    print(f"[v2gist] FINAL held-out relMSE={final[0]:.4f} tail={final[1]:.4f} "
          f"(baseline {base[0]:.4f}/{base[1]:.4f}; tail {closed:.0f}% closed)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({
        "gate": [g.detach().cpu() for g in gate],
        "lora": None if args.gate_only else m.get_lora_state_dict(),
        "meta": {"hf_id": args.hf_id, "window": args.window, "block_size": args.block_size or None,
                 "mode": args.mode, "gammas": args.gammas, "nland": args.nland, "steps": args.steps,
                 "gate_only": bool(args.gate_only), "train_manifest": args.train_manifest, "init": args.init,
                 "val_relmse": {"baseline": base, "final": final}},
    }, args.out)
    json.dump({"baseline": base, "final": final, "tail_closed_pct": closed},
              open(args.out.replace(".pt", ".val.json"), "w"), indent=2)
    print(f"[v2gist] saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
