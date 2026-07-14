"""P2 point 3 scaled: full fine-tune on a LARGE real TTS corpus (LibriTTS-R) to fix the
full-ft overfitting (652M params memorized 40 examples: train 0.005 vs held-out 0.028).

Two-model design so we can stream a big corpus (no precompute-all): a FROZEN original teacher
(full attention) supplies conditioning targets on the fly; the trainable student (bounded
sink+window+gist cache, ALL weights) matches. Trains all backbone weights + the gist gate.
fp32 loss. Warm-starts the student's gist gate from the DAgger gist.

Usage: python p2_fullft_scaled.py --steps 4000 --lr 2e-5 --n_train 8000 --n_val 200
"""
import os, sys, argparse, time, glob, json, random
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
import torch
from torch.utils.data import DataLoader
from huggingface_hub import snapshot_download
from voxcpm.model.voxcpm import VoxCPMModel
from voxcpm.training.data import HFVoxCPMDataset, BatchProcessor, load_audio_text_datasets
from gistkv.src.train.windowed_mask import conditioning_forward
from gistkv.src.train.gist_attn import install_gist_attn, set_gist, build_gist_masks, gist_gate_params
from gistkv.scripts.p2_distill_gist import rel_metrics

DATA = "/root/gistKV/gistkv/data/p2"
LIBRI = "/workspace/libritts_r"


def build_manifest(n_train, n_val):
    """Scan extracted LibriTTS-R for (text, wav) pairs -> train/val manifests."""
    rows = []
    for txt in glob.glob(f"{LIBRI}/**/*.normalized.txt", recursive=True):
        wav = txt.replace(".normalized.txt", ".wav")
        if os.path.exists(wav):
            t = open(txt).read().strip()
            if 5 <= len(t.split()) <= 60:
                rows.append({"text": t, "audio": os.path.abspath(wav)})
    random.Random(0).shuffle(rows)
    rows = rows[: n_train + n_val]
    os.makedirs(f"{DATA}", exist_ok=True)
    open(f"{DATA}/libri_val.jsonl", "w").write("\n".join(json.dumps(r) for r in rows[:n_val]) + "\n")
    open(f"{DATA}/libri_train.jsonl", "w").write("\n".join(json.dumps(r) for r in rows[n_val:]) + "\n")
    print(f"[scaled] manifest: {len(rows)-n_val} train, {n_val} val (from {len(rows)} scanned pairs)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--n_train", type=int, default=8000)
    ap.add_argument("--n_val", type=int, default=200)
    ap.add_argument("--init_gate", default=f"{DATA}/gist_dagger.pt")
    ap.add_argument("--out", default=f"{DATA}/fullft_scaled.pt")
    ap.add_argument("--use_existing", type=int, default=0)
    args = ap.parse_args()

    if not args.use_existing: build_manifest(args.n_train, args.n_val)
    path = snapshot_download("openbmb/VoxCPM-0.5B")
    dt = torch.bfloat16
    # frozen teacher (original weights, full attention)
    T = VoxCPMModel.from_local(path, optimize=False, training=False, lora_config=None, device="cuda").eval()
    for p in T.parameters(): p.requires_grad_(False)
    # trainable student (all backbone weights) with gist cache
    M = VoxCPMModel.from_local(path, optimize=False, training=True, lora_config=None, device="cuda").to("cuda")
    M.train(); install_gist_attn(M.base_lm, M.residual_lm)
    gate = gist_gate_params(M.base_lm, M.residual_lm)
    if os.path.exists(args.init_gate):
        ck = torch.load(args.init_gate, map_location="cuda")
        for g, sv in zip(gate, ck["gate"]):
            if g.shape == sv.shape: g.data.copy_(sv.to(g.device, g.dtype))
        print(f"[scaled] warm-started gist gate from {args.init_gate}", flush=True)
    print(f"[scaled] trainable={sum(p.numel() for p in M.parameters() if p.requires_grad)/1e6:.0f}M", flush=True)

    sr = M.audio_vae.sample_rate
    def prep(mf):
        ds, _ = load_audio_text_datasets(train_manifest=mf, val_manifest=None, sample_rate=sr)
        return ds.map(lambda b: {"text_ids": [M.text_tokenizer(t) for t in b["text"]]}, batched=True, remove_columns=["text"])
    tl = DataLoader(HFVoxCPMDataset(prep(f"{DATA}/libri_train.jsonl")), batch_size=1, shuffle=True, collate_fn=HFVoxCPMDataset.collate_fn, drop_last=True)
    vl = DataLoader(HFVoxCPMDataset(prep(f"{DATA}/libri_val.jsonl")), batch_size=1, shuffle=False, collate_fn=HFVoxCPMDataset.collate_fn)
    bp = BatchProcessor(config=M.config, audio_vae=M.audio_vae, dataset_cnt=1, device="cuda")
    params = gate + [p for p in M.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    def teacher(p):
        with torch.no_grad(), torch.autocast("cuda", dtype=dt):
            return conditioning_forward(T, p["text_tokens"], p["text_mask"], p["audio_feats"], p["audio_mask"]).float()
    def student(p, grad):
        win, decay = build_gist_masks(p["text_mask"], args.window)
        set_gist(True, win, decay, M.base_lm, M.residual_lm)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx, torch.autocast("cuda", dtype=dt):
            return conditioning_forward(M, p["text_tokens"], p["text_mask"], p["audio_feats"], p["audio_mask"])

    def run_val():
        M.eval(); rt = 0.0; n = 0
        for b in vl:
            p = bp(b)
            if p["audio_feats"].shape[1] < args.window + 8: continue
            dw = student(p, False).float(); _, t = rel_metrics(dw, teacher(p), p["loss_mask"]); rt += t; n += 1
        M.train(); return rt / max(n, 1)

    print(f"[scaled] baseline held-out tail relMSE={run_val():.4f}", flush=True)
    step = 0; t0 = time.time(); opt.zero_grad(); it = iter(tl)
    while step < args.steps:
        try: b = next(it)
        except StopIteration: it = iter(tl); b = next(it)
        p = bp(b)
        if p["audio_feats"].shape[1] < args.window + 8: continue
        dw = student(p, True)
        d = (dw.float() - teacher(p)).pow(2).mean(-1); mk = p["loss_mask"].float()
        loss = (d * mk).sum() / mk.sum().clamp(min=1) / args.accum
        loss.backward()
        if (step + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
        if step % 200 == 0:
            print(f"[scaled] step {step}/{args.steps} mse={loss.item()*args.accum:.4f} val_tail={run_val():.4f} ({(time.time()-t0)/max(step,1):.2f}s/step)", flush=True)
        step += 1

    print(f"[scaled] FINAL held-out tail relMSE={run_val():.4f}", flush=True)
    sd = {k: v.detach().cpu() for k, v in M.state_dict().items() if "audio_vae" not in k}
    torch.save({"model": sd, "gate": [g.detach().cpu() for g in gate]}, args.out)
    print(f"[scaled] saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
