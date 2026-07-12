"""P2 rung2 — scheduled-sampling / free-running distillation (the real exposure-bias fix).

The noise-aug fix failed because Gaussian noise is trivially denoisable and doesn't match
the STRUCTURED drift of the student's own generations. Here we use the real drift:
  1. student(gist) forward on TEACHER feats -> dit_1
  2. run the student's diffusion head on dit_1 -> z_pred (its ACTUAL predictions), detach
  3. mix: input_feats = teacher feats where rand<(1-p_ss) else z_pred  (scheduled sampling)
  4. student(gist) forward on the MIXED feats -> dit_2
  5. loss = MSE(dit_2, teacher full-attention dit)  -> reproduce clean conditioning from
     its own drifted history. p_ss ramps 0 -> ss_max over training (curriculum).

Only gate + LoRA train. fp32 loss. Usage: python p2_distill_ss.py --steps 1500 --ss_max 0.5
"""
import os, sys, argparse, time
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
from gistkv.scripts.p2_distill_gist import prep, rel_metrics

DATA = "/root/gistKV/gistkv/data/p2"


def teacher_dit(m, tt, tm, af, am):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        set_gist(False, None, None, m.base_lm, m.residual_lm)
        return conditioning_forward(m, tt, tm, af, am)


def student_dit(m, W, gamma, tt, tm, af, am):
    win, decay = build_gist_masks(tm, W, gamma)
    set_gist(True, win, decay, m.base_lm, m.residual_lm)
    return conditioning_forward(m, tt, tm, af, am)


def predict_feats(m, dit, af):
    """Run the student diffusion head on its conditioning -> predicted feats [B,T,P,D] (detached)."""
    B, T, P, D = af.shape
    mu = rearrange(dit, "b t c -> (b t) c")
    feat_cond = torch.cat((torch.zeros_like(af[:, 0:1]), af[:, :-1]), dim=1)
    feat_cond = rearrange(feat_cond, "b t p d -> (b t) p d").transpose(1, 2).contiguous()  # [(bt),D,P]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        seq = m.feat_decoder(mu=mu, patch_size=P, cond=feat_cond, n_timesteps=10)  # [(bt),D,P]
    return rearrange(seq.float(), "(b t) d p -> b t p d", b=B, t=T).detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--ss_max", type=float, default=0.5)  # max scheduled-sampling prob
    ap.add_argument("--init", default=f"{DATA}/gist_n20.pt")  # warm-start from a trained gist
    ap.add_argument("--out", default=f"{DATA}/gist_ss.pt")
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
        for g, saved in zip(gate, ck["gate"]):
            g.data.copy_(saved.to(g.device, g.dtype))
        print(f"[ss] warm-started from {args.init}", flush=True)
    m.set_lora_enabled(True)

    sr = m.audio_vae.sample_rate
    train_ds = prep(f"{DATA}/ltrain.jsonl", m.text_tokenizer, sr)
    val_ds = prep(f"{DATA}/lval.jsonl", m.text_tokenizer, sr)
    bp = BatchProcessor(config=m.config, audio_vae=m.audio_vae, dataset_cnt=1, device="cuda")
    col = HFVoxCPMDataset.collate_fn
    tl = DataLoader(HFVoxCPMDataset(train_ds), batch_size=1, shuffle=True, collate_fn=col, drop_last=True)
    vl = DataLoader(HFVoxCPMDataset(val_ds), batch_size=1, shuffle=False, collate_fn=col)
    params = gate + [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    def run_val():
        m.eval(); rt = 0.0; n = 0
        with torch.no_grad():
            for b in vl:
                p = bp(b)
                df = teacher_dit(m, p["text_tokens"], p["text_mask"], p["audio_feats"], p["audio_mask"]).float()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    dw = student_dit(m, args.window, args.gamma, p["text_tokens"], p["text_mask"], p["audio_feats"], p["audio_mask"])
                _, t = rel_metrics(dw.float(), df, p["loss_mask"]); rt += t; n += 1
        m.train(); return rt / max(n, 1)

    print(f"[ss] baseline held-out tail relMSE={run_val():.4f}", flush=True)
    step = 0; t0 = time.time(); opt.zero_grad(); it = iter(tl)
    while step < args.steps:
        try: b = next(it)
        except StopIteration: it = iter(tl); b = next(it)
        p = bp(b)
        tt, tm, af, am, lm = p["text_tokens"], p["text_mask"], p["audio_feats"], p["audio_mask"], p["loss_mask"]
        df = teacher_dit(m, tt, tm, af, am).float()
        p_ss = args.ss_max * min(1.0, step / (0.3 * args.steps))     # ramp the SS probability
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            dit1 = student_dit(m, args.window, args.gamma, tt, tm, af, am)
        z_pred = predict_feats(m, dit1, af)                          # student's own feats
        mix = torch.rand(am.shape, device=am.device).unsqueeze(-1).unsqueeze(-1) < p_ss  # [B,T,1,1]
        af_mixed = torch.where(mix & (am.bool().unsqueeze(-1).unsqueeze(-1)), z_pred, af)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            dit2 = student_dit(m, args.window, args.gamma, tt, tm, af_mixed, am)
        d = (dit2.float() - df).pow(2).mean(-1); mk = lm.float()
        loss = (d * mk).sum() / mk.sum().clamp(min=1) / args.accum
        loss.backward()
        if (step + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
        if step % 100 == 0:
            print(f"[ss] step {step}/{args.steps} p_ss={p_ss:.2f} loss={loss.item()*args.accum:.4f} ({(time.time()-t0)/max(step,1):.2f}s/step)", flush=True)
        step += 1

    print(f"[ss] FINAL held-out tail relMSE={run_val():.4f}", flush=True)
    torch.save({"lora": m.get_lora_state_dict(), "gate": [g.detach().cpu() for g in gate]}, args.out)
    print(f"[ss] saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
