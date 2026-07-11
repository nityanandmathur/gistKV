"""P1 figures from results/p1_pilot/summary.json + per-arm metrics_*.json:
  fig_drift.png  — spksim per 30s segment on the long set (H2 drift curves)
  fig_h1.png     — short-form WER / spksim / SIG-MOS per arm vs the H1 bands
  fig_overgen.png — generated duration per arm / set (W256 rambling signal)
"""
import os, sys, json, glob, argparse
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"full": "#A63D40", "sink_window_W256": "#C77D2E", "sink_window_W512": "#0E7C7B", "sink_window_W1024": "#4A5899"}
def col(a): return COL.get(a, "#666")
def short(a): return "full" if a == "full" else "W" + a.split("W")[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="results/p1_pilot"); args = ap.parse_args()
    run = f"/root/gistKV/{args.run}" if not args.run.startswith("/") else args.run
    S = json.load(open(f"{run}/summary.json"))
    arms = S["arms"]; q = S["quality"]

    # ---- drift curve (long set spksim per 30s) ----
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for a in arms:
        curve = q.get(a, {}).get("long", {}).get("spksim_curve") or []
        if curve:
            ax.plot(np.arange(len(curve)) * 30, curve, marker="o", ms=4, color=col(a), label=short(a))
    ax.set_xlabel("position in 5-min generation (s)"); ax.set_ylabel("speaker sim vs reference (per 30s)")
    ax.set_title("H2 drift curve — long set"); ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(f"{run}/fig_drift.png", dpi=140); plt.close(fig)

    # ---- H1 short-form bars ----
    metrics = [("wer", "WER (lower better)"), ("spksim_avg", "spk-sim (higher better)"), ("sigmos", "SIG-MOS")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (m, title) in zip(axes, metrics):
        vals = [q.get(a, {}).get("short", {}).get(m) for a in arms]
        ax.bar([short(a) for a in arms], [v if v is not None else 0 for v in vals],
               color=[col(a) for a in arms])
        ax.set_title(title, fontsize=10); ax.tick_params(axis="x", labelsize=8)
        for i, v in enumerate(vals):
            if v is not None: ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    fig.suptitle("H1 short-form quality (10s)", fontsize=11); fig.tight_layout()
    fig.savefig(f"{run}/fig_h1.png", dpi=140); plt.close(fig)

    # ---- over-generation (duration per set) ----
    occ = S["occupancy"]; sets = ["short", "mid", "long"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(sets)); w = 0.8 / max(1, len(arms))
    for j, a in enumerate(arms):
        durs = [np.mean([r["dur_s"] for r in occ[a][s]]) if occ[a][s] else 0 for s in sets]
        ax.bar(x + j * w, durs, w, color=col(a), label=short(a))
    ax.set_xticks(x + w * (len(arms) - 1) / 2); ax.set_xticklabels(["short~10s", "mid~1min", "long~5min"])
    ax.set_ylabel("mean generated duration (s)"); ax.set_title("Generated length per arm (over-generation = rambling)")
    ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25, axis="y")
    fig.tight_layout(); fig.savefig(f"{run}/fig_overgen.png", dpi=140); plt.close(fig)

    print(f"WROTE {run}/fig_drift.png, fig_h1.png, fig_overgen.png")


if __name__ == "__main__":
    main()
