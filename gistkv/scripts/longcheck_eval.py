"""Evaluate the long-form confirmation sweep: WER + speaker-sim per item for each
absolute window, with mean +/- std, to see if a large absolute window is
CONSISTENTLY coherent (H2 falsified) or high-variance (drift real)."""
import os, sys, json, glob
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
import numpy as np, soundfile as sf
sys.path.insert(0, "/root/gistKV")
from gistkv.src.eval.wer import compute_wer
from gistkv.src.eval.spksim import compute_spksim

SR = 16000
run = sys.argv[1] if len(sys.argv) > 1 else "results/p1_longcheck"
run = f"/root/gistKV/{run}"
filters = sys.argv[2:]  # optional arm-name substrings; empty = all
out_suffix = ("_" + "_".join(filters)) if filters else ""
rows = []
for d in sorted(glob.glob(f"{run}/*/gen_meta.jsonl")):
    arm = d.split("/")[-2]
    if filters and not any(f in arm for f in filters):
        continue
    for r in [json.loads(l) for l in open(d)]:
        wav, _ = sf.read(r["wav"]); ref, _ = sf.read(r["ref_wav"])
        wer = compute_wer(wav, SR, r["reference_text"])["wer_pooled"]
        try:
            spk = compute_spksim(wav, ref, SR)
            spk_avg, spk_late = round(spk["spksim_avg"], 4), round(spk["spksim_late"], 4)
        except Exception as e:  # WavLM needs a minimum segment length; don't crash the run
            spk_avg = spk_late = float("nan")
            print(f"  [spksim failed {arm}/{r['item_id']}: {e}]", flush=True)
        rec = {"arm": arm, "item": r["item_id"], "dur_s": r["dur_s"], "occ": r["occ_patches"],
               "capped": r["dur_s"] >= 415, "wer": round(wer, 4),
               "spk_avg": spk_avg, "spk_late": spk_late}
        rows.append(rec)
        print(f"{arm:30} {rec['item']} dur={rec['dur_s']:>6} cap={rec['capped']} "
              f"WER={rec['wer']:>7} spk_avg={rec['spk_avg']} spk_late={rec['spk_late']}", flush=True)

print("\n=== per-arm summary (mean +/- std over items) ===")
summ = {}
for arm in sorted(set(r["arm"] for r in rows)):
    sub = [r for r in rows if r["arm"] == arm]
    wers = [r["wer"] for r in sub]; durs = [r["dur_s"] for r in sub]
    caps = sum(r["capped"] for r in sub); spkl = [r["spk_late"] for r in sub]
    summ[arm] = {"n": len(sub), "wer_mean": round(float(np.mean(wers)), 4), "wer_std": round(float(np.std(wers)), 4),
                 "wer_max": round(max(wers), 4), "dur_mean": round(float(np.mean(durs)), 1),
                 "n_capped": caps, "spk_late_mean": round(float(np.nanmean(spkl)), 4)}
    print(f"  {arm:30} n={summ[arm]['n']} WER {summ[arm]['wer_mean']}+/-{summ[arm]['wer_std']} "
          f"(max {summ[arm]['wer_max']}) capped {caps}/{len(sub)} dur~{summ[arm]['dur_mean']}s "
          f"spk_late~{summ[arm]['spk_late_mean']}")

json.dump({"rows": rows, "summary": summ}, open(f"{run}/longcheck_eval{out_suffix}.json", "w"), indent=2)
print(f"\nWROTE {run}/longcheck_eval{out_suffix}.json")
