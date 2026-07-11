"""P1 analysis: run the quality grid per (arm, duration set) on the sweep outputs,
then test H1 (short-form neutrality) and H2 (long-form drift) per EVALS.md bands.

Reference arm = 'full' (pre-registered). We ALSO report the largest-window hybrid
arm as a numerical-noise-floor control, because the hybrid code path differs from
stock in bf16 even with no eviction (see results/p1_smoke).

  CUDA_VISIBLE_DEVICES=4 python gistkv/scripts/p1_metrics.py --run results/p1_pilot
"""
import os, sys, json, glob, argparse, re
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
from gistkv.src.eval.quality_grid import run_quality_grid

SR = 16000
SETS = ["short", "mid", "long"]  # 10s / 1min / 5min points
# H1 pre-registered bands (EVALS.md). WER Δ interpreted in percentage points.
BANDS = {"wer_pp": 0.3, "spksim_avg": -0.005, "sigmos": -0.05}


def load_meta(arm_dir):
    recs = [json.loads(l) for l in open(f"{arm_dir}/gen_meta.jsonl")]
    return recs


def grid_for(recs, sr, arm, out_json):
    items = [{"item_id": r["item_id"], "reference_text": r["reference_text"], "ref_wav": r["ref_wav"]} for r in recs]
    wavs = [r["wav"] for r in recs]
    return run_quality_grid(items, wavs, sr, arm, out_json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/p1_pilot")
    args = ap.parse_args()
    run = f"/root/gistKV/{args.run}" if not args.run.startswith("/") else args.run

    arm_dirs = sorted(d for d in glob.glob(f"{run}/*") if os.path.exists(f"{d}/gen_meta.jsonl"))
    arms = {os.path.basename(d): load_meta(d) for d in arm_dirs}
    print("arms:", list(arms), flush=True)

    # quality grid per (arm, set)
    grids = {}  # grids[arm][set] = metrics dict
    for arm, recs in arms.items():
        grids[arm] = {}
        for s in SETS:
            sub = [r for r in recs if r["set"] == s]
            if not sub:
                continue
            out = f"{run}/{arm}/metrics_{s}.json"
            if os.path.exists(out):  # reuse the expensive WER/spksim pass
                grids[arm][s] = json.load(open(out))
                print(f"  grid {arm}/{s} cached", flush=True)
            else:
                print(f"  grid {arm}/{s} ({len(sub)} items)...", flush=True)
                grids[arm][s] = grid_for(sub, SR, arm, out)

    ref = "full"
    def _wnum(a):
        m = re.search(r"W(\d+)", a)
        return int(m.group(1)) if m else 0
    hyb_arms = sorted([a for a in arms if a != ref], key=_wnum)
    noise_ref = hyb_arms[-1] if hyb_arms else None  # largest-W hybrid = noise floor

    def get(arm, s, key):
        g = grids.get(arm, {}).get(s)
        return None if g is None else g.get(key)

    # ---- H1: short-form neutrality (vs full) ----
    h1 = {}
    for arm in hyb_arms:
        if "short" not in grids.get(arm, {}):
            continue
        d_wer_pp = (get(arm, "short", "wer") - get(ref, "short", "wer")) * 100
        d_spk = get(arm, "short", "spksim_avg") - get(ref, "short", "spksim_avg")
        d_sig = get(arm, "short", "sigmos") - get(ref, "short", "sigmos")
        in_band = (d_wer_pp <= BANDS["wer_pp"]) and (d_spk >= BANDS["spksim_avg"]) and (d_sig >= BANDS["sigmos"])
        h1[arm] = {"d_wer_pp": round(d_wer_pp, 3), "d_spksim_avg": round(d_spk, 4),
                   "d_sigmos": round(d_sig, 3), "in_H1_band_vs_full": bool(in_band)}

    # ---- H2: long-form drift (late-window degradation) ----
    h2 = {}
    for arm in hyb_arms:
        if "long" not in grids.get(arm, {}):
            continue
        late_arm = get(arm, "long", "spksim_late")
        late_full = get(ref, "long", "spksim_late")
        drift_arm = get(arm, "long", "prosody").get("drift") if get(arm, "long", "prosody") else {}
        h2[arm] = {
            "spksim_late_arm": round(late_arm, 4) if late_arm is not None else None,
            "spksim_late_full": round(late_full, 4) if late_full is not None else None,
            "d_spksim_late_vs_full": round(late_arm - late_full, 4) if (late_arm is not None and late_full is not None) else None,
            "prosody_drift": {k: round(v, 4) for k, v in drift_arm.items()} if drift_arm else {},
        }

    summary = {
        "run": args.run, "arms": list(arms), "reference_arm": ref, "noise_floor_arm": noise_ref,
        "note": "Compare hybrid arms to each other for the true eviction effect; 'full' is the "
                "pre-registered reference but the hybrid code path adds a bf16 noise floor "
                "(estimate it from full vs the largest-W hybrid on the short set, where W>>gen).",
        "quality": {arm: {s: {k: grids[arm][s].get(k) for k in
                               ("wer", "spksim_avg", "spksim_late", "spksim_curve", "sigmos", "prosody")}
                          for s in grids[arm]} for arm in grids},
        "H1_short_form_neutrality": h1,
        "H2_long_form_drift": h2,
        "occupancy": {arm: {s: [ {"item": r["item_id"], "occP": r["occ_patches"], "occ_MB": r["occ_kv_MB"],
                                   "dur_s": r["dur_s"], "evict": r["n_evicted"]}
                                 for r in arms[arm] if r["set"] == s] for s in SETS} for arm in arms},
    }
    out = f"{run}/summary.json"
    json.dump(summary, open(out, "w"), indent=2)
    print("\n=== H1 (short-form neutrality vs full) ===")
    for arm, v in h1.items():
        print(f"  {arm}: dWER={v['d_wer_pp']}pp dSpk={v['d_spksim_avg']} dSIG={v['d_sigmos']} "
              f"-> {'IN-BAND' if v['in_H1_band_vs_full'] else 'OUT'}")
    print("\n=== H2 (long-form drift: spksim_late) ===")
    for arm, v in h2.items():
        print(f"  {arm}: late={v['spksim_late_arm']} full_late={v['spksim_late_full']} "
              f"d={v['d_spksim_late_vs_full']}")
    print(f"\nWROTE {out}")


if __name__ == "__main__":
    main()
