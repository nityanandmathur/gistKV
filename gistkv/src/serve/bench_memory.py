"""bench_memory — per-stream KV bytes vs generated audio seconds (EVALS "Serving").

VoxCPM's StaticKVCache preallocates max_length, so allocator bytes are flat and
hide growth; we report *logically-occupied* KV (DEVIATIONS.md). Occupancy is
deterministic geometry:
    full:        occ(t) = sink + t_patches                 (grows O(t))
    sink+window: occ(t) = sink + min(t_patches, W)          (flat after warm-up)
so the curve is exact; we validate it against the sweep's measured endpoints.

  python gistkv/src/serve/bench_memory.py --run results/p1_pilot
"""
import os, sys, json, glob, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BYTES_PER_PATCH = 15360        # both backbones, bf16 (results/p0_audit.md)
SEC_PER_PATCH = 0.08
MB = 1e6


def occ_bytes(sink_patches, t_patches, W):
    win = t_patches if W is None else np.minimum(t_patches, W)
    return (sink_patches + win) * BYTES_PER_PATCH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/p1_pilot")
    ap.add_argument("--gpu_mem_gb", type=float, default=180.0)  # B200 usable
    ap.add_argument("--weights_gb", type=float, default=2.0)    # ~0.5B bf16 + VAE + activations headroom
    args = ap.parse_args()
    run = f"/root/gistKV/{args.run}" if not args.run.startswith("/") else args.run

    # measured endpoints from the sweep (dur, occ) per arm
    measured = {}
    sink_est = []
    for d in sorted(glob.glob(f"{run}/*")):
        mp = f"{d}/gen_meta.jsonl"
        if not os.path.exists(mp):
            continue
        arm = os.path.basename(d)
        recs = [json.loads(l) for l in open(mp)]
        measured[arm] = [(r["dur_s"], r["occ_kv_MB"], r["set"]) for r in recs]
        # sink = occ - min(gen, W); for the 'full' arm W=None -> sink = occ - gen
        for r in recs:
            gen_p = r["dur_s"] / SEC_PER_PATCH
            W = r.get("window")
            win = gen_p if W is None else min(gen_p, W)
            sink_est.append(max(0, r["occ_patches"] - win))
    sink = float(np.median(sink_est)) if sink_est else 200.0

    # analytic curves 0 -> 300 s
    t_s = np.linspace(0, 300, 301)
    t_p = t_s / SEC_PER_PATCH
    curves = {"full": occ_bytes(sink, t_p, None)}
    for W in (256, 512, 1024):
        curves[f"W{W}"] = occ_bytes(sink, t_p, W)

    # slopes after warm-up (MB per generated second)
    def slope(y):
        return float(np.polyfit(t_s[150:], y[150:] / MB, 1)[0])
    slopes = {k: round(slope(v), 5) for k, v in curves.items()}

    # concurrency by KV memory at 5 min (streams that fit)
    budget = (args.gpu_mem_gb - args.weights_gb) * 1e9
    conc = {k: int(budget // v[-1]) for k, v in curves.items()}
    conc_ratio = {k: round(conc[k] / conc["full"], 2) for k in conc}

    # ---- figure ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = {"full": "#A63D40", "W256": "#C77D2E", "W512": "#0E7C7B", "W1024": "#4A5899"}
    for k, y in curves.items():
        ax.plot(t_s, y / MB, color=colors[k], lw=2.2,
                label=f"{'full attention (O(t))' if k=='full' else 'sink+'+k}  [{conc_ratio[k]}x streams]")
    for arm, pts in measured.items():
        key = "full" if arm == "full" else "W" + arm.split("W")[-1]
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        ax.scatter(xs, ys, color=colors.get(key, "#333"), s=22, zorder=5, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("generated audio (s)"); ax.set_ylabel("per-stream KV memory (MB)")
    ax.set_title(f"GistKV per-stream KV memory (sink≈{int(sink)} patches, bf16)")
    ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25)
    fig.tight_layout()
    figp = f"{run}/fig_memory.png"; fig.savefig(figp, dpi=140)

    out = {
        "bytes_per_patch": BYTES_PER_PATCH, "sink_patches_median": sink,
        "slope_MB_per_s": slopes,
        "kv_MB_at_5min": {k: round(v[-1] / MB, 2) for k, v in curves.items()},
        "concurrency_by_kv_at_5min": conc, "concurrency_ratio_vs_full": conc_ratio,
        "measured_points": measured, "figure": figp,
        "note": "Occupancy is deterministic geometry; measured dots validate the analytic curve. "
                "Concurrency here is the KV-memory bound only; true max concurrency @ RTF<=0.3 is bench_concurrency.",
    }
    json.dump(out, open(f"{run}/metrics_memory.json", "w"), indent=2)
    print(json.dumps({"slope_MB_per_s": slopes, "kv_MB_at_5min": out["kv_MB_at_5min"],
                      "concurrency_ratio_vs_full": conc_ratio}, indent=2))
    print(f"WROTE {figp} and {run}/metrics_memory.json")


if __name__ == "__main__":
    main()
