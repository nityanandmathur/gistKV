"""E5a · which VoxCPM2 heads need long history? (training-free, one GPU)

Teacher-forced full-attention forward over real long-form speech (the E3 teacher hold-out),
scoring per (layer, KV head) the attention mass audio queries place on keys a W-window
would evict. Writes one head-window file per memory budget for GistKVModel(head_windows=...):

  python gistkv/scripts/p5_head_probe.py --manifest runs/p5/data/teacher_val.jsonl --window 256 \
      --budgets 384 512 --w_small 256 --w_large 2048 --out runs/p5/heads/v2_W256
"""
import argparse
import json

import _paths  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_id", default="openbmb/VoxCPM2")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--budgets", type=int, nargs="+", default=[384, 512])
    ap.add_argument("--w_small", type=int, default=256)
    ap.add_argument("--w_large", type=int, default=2048)
    ap.add_argument("--out", required=True, help="prefix; writes <out>_avg<budget>.json")
    args = ap.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from torch.utils.data import DataLoader
    from voxcpm.model.voxcpm2 import VoxCPM2Model
    from voxcpm.training.data import BatchProcessor, HFVoxCPMDataset, load_audio_text_datasets
    from gistkv.src.eval.head_probe import allocate_head_windows, probe_backbone
    from gistkv.src.train.windowed_mask import conditioning_forward_v2

    m = VoxCPM2Model.from_local(snapshot_download(args.hf_id), optimize=False, training=True, device="cuda").to("cuda").eval()
    ds, _ = load_audio_text_datasets(train_manifest=args.manifest, val_manifest=None, sample_rate=m.audio_vae.sample_rate)
    ds = ds.map(lambda b: {"text_ids": [m.text_tokenizer(t) for t in b["text"]]}, batched=True, remove_columns=["text"])
    bp = BatchProcessor(config=m.config, audio_vae=m.audio_vae, dataset_cnt=1, device="cuda")
    loader = DataLoader(HFVoxCPMDataset(ds), batch_size=1, shuffle=False, collate_fn=HFVoxCPMDataset.collate_fn)

    sums = {}
    n = 0
    for b in loader:
        if n >= args.n:
            break
        p = bp(b)
        tm = p["text_mask"][0]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16), \
                probe_backbone(m.base_lm, tm, args.window), probe_backbone(m.residual_lm, tm, args.window):
            conditioning_forward_v2(m, p["text_tokens"], p["text_mask"], p["audio_feats"], p["audio_mask"])
            for name, lm in (("base_lm", m.base_lm), ("residual_lm", m.residual_lm)):
                for i, layer in enumerate(lm.layers):
                    v = layer.self_attn._probe_out[-1].float()
                    sums[(name, i)] = sums.get((name, i), 0) + v
        n += 1
        print(f"[probe] example {n}: L={tm.numel()}", flush=True)
    if n == 0:
        raise SystemExit("no examples read from the manifest")
    scores = {k: (v / n).tolist() for k, v in sums.items()}
    for budget in args.budgets:
        alloc = allocate_head_windows(scores, budget, args.w_small, args.w_large)
        out = {"head_windows": alloc,
               "scores": {lm: [scores[(lm, i)] for i in range(len(alloc[lm]))] for lm in alloc},
               "meta": {"window": args.window, "avg_window": budget, "w_small": args.w_small,
                        "w_large": args.w_large, "n_examples": n, "manifest": args.manifest}}
        path = f"{args.out}_avg{budget}.json"
        json.dump(out, open(path, "w"), indent=2)
        n_large = sum(w == args.w_large for lm in alloc.values() for layer in lm for w in layer)
        print(f"[probe] budget {budget}: {n_large} long-window heads -> {path}", flush=True)


if __name__ == "__main__":
    main()
