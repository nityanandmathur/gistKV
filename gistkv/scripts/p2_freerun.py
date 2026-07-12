"""P2 parity: free-running rollout distillation — the faithful exposure-bias fix.

The student generates a K-patch segment AUTOREGRESSIVELY with its own gist+window+LoRA
conditioning (diffusion head in the loop), feeding its own predictions back, and matches the
teacher's conditioning trajectory. Crucially the gradient flows THROUGH the feedback
(z_pred[t] is differentiable, not detached), so the adaptive read (LoRA) learns how its own
output at t corrupts conditioning at t+1 — the missing signal that noise-aug and offline
DAgger lack (both of which failed to tame the full-LoRA over-reliance).

Trains LoRA + gist gate (the full adaptive read). Warm-start from the stable gate-only DAgger
gist. Short rollout K + few diffusion timesteps to bound cost/memory. fp32 loss.
Usage: python p2_freerun.py --K 6 --rollouts 800 --init gistkv/data/p2/gist_dagger.pt
"""
import os, sys, argparse, time, random
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
import torch
from torch.utils.data import DataLoader
from einops import rearrange
from huggingface_hub import snapshot_download
from voxcpm.model.voxcpm import VoxCPMModel, LoRAConfig
from voxcpm.training.data import HFVoxCPMDataset, BatchProcessor
from gistkv.src.train.windowed_mask import conditioning_forward
from gistkv.src.train.gist_attn import install_gist_attn, set_gist, build_gist_masks, gist_gate_params
from gistkv.scripts.p2_distill_gist import prep

DATA = "/root/gistKV/gistkv/data/p2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--K", type=int, default=6)              # rollout length (patches)
    ap.add_argument("--timesteps", type=int, default=6)      # diffusion steps in the loop (cheaper than 10)
    ap.add_argument("--rollouts", type=int, default=800)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--init", default=f"{DATA}/gist_dagger.pt")
    ap.add_argument("--out", default=f"{DATA}/gist_freerun.pt")
    args = ap.parse_args()

    path = snapshot_download("openbmb/VoxCPM-0.5B")
    lora = LoRAConfig(enable_lm=True, enable_dit=False, enable_proj=False,
                      target_modules_lm=["q_proj", "k_proj", "v_proj", "o_proj"], r=16, alpha=32, dropout=0.0)
    m = VoxCPMModel.from_local(path, optimize=False, training=True, lora_config=lora, device="cuda").to("cuda")
    m.train(); install_gist_attn(m.base_lm, m.residual_lm)
    gate = gist_gate_params(m.base_lm, m.residual_lm)
    if args.init and os.path.exists(args.init):
        ck = torch.load(args.init, map_location="cuda")
        m.load_state_dict({k: v.to(next(m.parameters()).dtype) for k, v in ck["lora"].items()}, strict=False)
        for g, sv in zip(gate, ck["gate"]):
            if g.shape == sv.shape: g.data.copy_(sv.to(g.device, g.dtype))
        print(f"[fr] warm-started from {args.init}", flush=True)
    m.set_lora_enabled(True)
    P = m.patch_size

    sr = m.audio_vae.sample_rate
    ds = prep(f"{DATA}/ltrain.jsonl", m.text_tokenizer, sr)
    bp = BatchProcessor(config=m.config, audio_vae=m.audio_vae, dataset_cnt=1, device="cuda")
    loader = DataLoader(HFVoxCPMDataset(ds), batch_size=1, shuffle=True, collate_fn=HFVoxCPMDataset.collate_fn, drop_last=True)
    params = gate + [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    def teacher_dit(tt, tm, af, am):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            set_gist(False, None, None, m.base_lm, m.residual_lm)
            return conditioning_forward(m, tt, tm, af, am)

    def diffuse_one(dit_last, cond_feat):
        # dit_last [B,1,Cdit], cond_feat [B,1,P,D] -> predicted feat [B,1,P,D] (grad kept for feedback)
        mu = rearrange(dit_last, "b t c -> (b t) c")
        cond = rearrange(cond_feat, "b t p d -> (b t) p d").transpose(1, 2).contiguous()
        seq = m.feat_decoder(mu=mu, patch_size=P, cond=cond, n_timesteps=args.timesteps)  # [(bt),D,P]
        return rearrange(seq, "(b t) d p -> b t p d", b=dit_last.size(0), t=1)

    step = 0; t0 = time.time(); opt.zero_grad(); rng = random.Random(0)
    it = iter(loader)
    while step < args.rollouts:
        try: b = next(it)
        except StopIteration: it = iter(loader); b = next(it)
        p = bp(b)
        tt, tm, af, am, lm = p["text_tokens"], p["text_mask"], p["audio_feats"], p["audio_mask"], p["loss_mask"]
        B, T, _, D = af.shape
        aud = (am.bool()[0]).nonzero().flatten()
        if aud.numel() < args.window + args.K + 8:
            step += 1; continue
        dfull = teacher_dit(tt, tm, af, am).float()
        # start the rollout deep in the evicting region: prefix up to s (teacher feats), roll K
        s0 = int(aud[args.window + 4].item())
        s = min(s0, int(aud[-args.K - 1].item()))
        gen = af[:, :s + 1].clone()                                  # teacher prefix (inclusive)
        loss = 0.0
        m.set_lora_enabled(True)
        for kk in range(args.K):
            cur = gen                                                # [B, L, P, D]
            L = cur.size(1)
            tt_k, tm_k, am_k = tt[:, :L], tm[:, :L], am[:, :L]
            win, decay = build_gist_masks(tm_k, args.window)
            set_gist(True, win, decay, m.base_lm, m.residual_lm)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dit = conditioning_forward(m, tt_k, tm_k, cur, am_k)  # [B,L,Cdit]
            pos = L - 1
            loss = loss + (dit[:, pos].float() - dfull[:, pos]).pow(2).mean()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = diffuse_one(dit[:, pos:pos + 1], cur[:, pos:pos + 1])  # student's own feat (grad -> feedback)
            gen = torch.cat([gen, z], dim=1)                          # feed own prediction back
        loss = loss / args.K / args.accum
        loss.backward()
        if (step + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
        if step % 50 == 0:
            print(f"[fr] rollout {step}/{args.rollouts} loss={loss.item()*args.accum*args.K:.4f} "
                  f"({(time.time()-t0)/max(step,1):.2f}s/it)", flush=True)
        step += 1

    torch.save({"lora": m.get_lora_state_dict(), "gate": [g.detach().cpu() for g in gate]}, args.out)
    print(f"[fr] saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
