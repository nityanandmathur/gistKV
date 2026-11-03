"""E9 · paper figures from the P5 summaries (CPU, matplotlib).

frontier : WER (mean and p90, with 95% CIs) vs mean KV MB per stream, one point per arm.
server   : p95 RTF vs concurrent streams N, one line per server arm (+ the RTF target).
drift    : per-segment WER (or UTMOS) curve averaged over generations, one line per arm.

  python gistkv/scripts/p5_plots.py frontier --summary results/p5/e4_gist.json --out results/p5/figs/frontier.png
  python gistkv/scripts/p5_plots.py server --bench runs/p5/server/*.json --out results/p5/figs/server.png
  python gistkv/scripts/p5_plots.py drift --glob 'runs/p5/grid/*.jsonl' --metric wer_curve --out results/p5/figs/drift.png
"""
import argparse
import glob
import json
import os

import _paths  # noqa: F401


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def frontier(args):
    plt = _plt()
    arms = json.load(open(args.summary))["arms"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    for ax, stat in zip(axes, ("mean", "p90")):
        for name, s in arms.items():
            if "kv_mb" not in s:
                raise SystemExit(f"arm {name} has no kv_mb; rerun p5_wer_grid.py")
            x, ci = s["kv_mb"]["point"], s[stat]
            ax.errorbar(x, ci["point"], yerr=[[ci["point"] - ci["lo"]], [ci["hi"] - ci["point"]]], fmt="o", capsize=3)
            ax.annotate(name, (x, ci["point"]), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.set_xscale("log")
        ax.set_xlabel("KV per stream at end of generation (MB, log)")
        ax.set_ylabel(f"{stat} WER (95% CI)")
    fig.tight_layout()
    _save(fig, args.out)


def server(args):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 3.6))
    target = None
    for f in sorted({p for g in args.bench for p in glob.glob(g)}):
        d = json.load(open(f))
        rows = [r for r in d.get("rows", []) if r["rtf_p95"] is not None]
        if rows:
            ax.plot([r["N"] for r in rows], [r["rtf_p95"] for r in rows], marker="o",
                    label=f"{d['tag']} (max {d.get('max_concurrency')})")
            target = d["rtf_target"]
    if target is None:
        raise SystemExit("no bench rows found")
    ax.axhline(target, ls="--", lw=1, color="gray")
    ax.set_xlabel("concurrent streams N")
    ax.set_ylabel("p95 per-stream RTF")
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, args.out)


def drift(args):
    import numpy as np
    from gistkv.src.eval.stats import group_by, load_jsonl
    plt = _plt()
    recs = load_jsonl(sorted({p for g in args.glob for p in glob.glob(g)}))
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for arm, rs in sorted(group_by(recs).items()):
        curves = [r[args.metric] for r in rs if r.get(args.metric)]
        if not curves:
            continue
        n = min(len(c) for c in curves)
        m = np.nanmean(np.array([c[:n] for c in curves], dtype=float), axis=0)
        ax.plot(np.arange(n) * args.segment_s / 60, m, label=arm)
    ax.set_xlabel("minutes into generation")
    ax.set_ylabel(args.metric)
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, args.out)


def _save(fig, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=200)
    print(f"[plots] -> {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("frontier")
    a.add_argument("--summary", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("server")
    b.add_argument("--bench", nargs="+", required=True)
    b.add_argument("--out", required=True)
    c = sub.add_parser("drift")
    c.add_argument("--glob", nargs="+", required=True)
    c.add_argument("--metric", default="wer_curve")
    c.add_argument("--segment_s", type=float, default=30.0)
    c.add_argument("--out", required=True)
    args = ap.parse_args()
    {"frontier": frontier, "server": server, "drift": drift}[args.cmd](args)


if __name__ == "__main__":
    main()
