"""Summarize P5 grid JSONL into the tables the paper uses (EVALS.md §"P5 statistics").

  python gistkv/scripts/p5_summarize.py --name e2_frontier --glob 'runs/p5/grid/*.jsonl' \
      --compare full:w512b w256b:gist_w256b --out_dir results/p5

Writes <out_dir>/<name>.md (tables) and <name>.json (everything, machine-readable):
per-arm mean / median / p90 / runaway rate with item-cluster 95% CIs, a coverage report
(arms must share items x seeds), paired deltas for each --compare A:B, failure classes.
"""
import argparse
import glob
import json
import os
from collections import Counter

import _paths  # noqa: F401
from gistkv.src.eval import stats
from gistkv.src.eval.runaway import classify_failure


def summarize(records, compares, arms=None):
    by_arm = stats.group_by(records)
    arms = arms or sorted(by_arm)
    summ = {a: stats.summarize_arm(by_arm[a]) for a in arms}
    pairs = {}
    for spec in compares:
        a, b = spec.split(":")
        pairs[spec] = stats.paired_delta(by_arm[a], by_arm[b])
    failures = {a: dict(Counter(classify_failure(r) for r in by_arm[a])) for a in arms}
    coverage = {a: len(missing) for a, missing in stats.coverage_report([r for r in records if r["arm"] in arms]).items()}
    return {"arms": summ, "paired": pairs, "failures": failures, "missing_pairs": coverage}


def to_markdown(name, res):
    lines = [f"# {name}", "", stats.markdown_table(res["arms"]), ""]
    if any(res["missing_pairs"].values()):
        lines += ["**Coverage warning** — (item, seed) pairs missing per arm: "
                  + ", ".join(f"{a}: {n}" for a, n in res["missing_pairs"].items() if n), ""]
    if res["paired"]:
        lines += ["| A:B | pairs | mean Δ(B−A) WER [95% CI] | B better | sign-test p |", "|---|---|---|---|---|"]
        for spec, d in res["paired"].items():
            ci = d["delta_mean"]
            lines.append(f"| {spec} | {d['n_pairs']} | {ci['point']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}] "
                         f"| {100 * d['frac_b_better']:.0f}% | {d['sign_test_p']:.3g} |")
        lines.append("")
    lines += ["| arm | " + " | ".join(["ok", "drift", "loop", "cap_hit"]) + " |", "|---|---|---|---|---|"]
    for a, f in res["failures"].items():
        lines.append(f"| {a} | " + " | ".join(str(f.get(k, 0)) for k in ["ok", "drift", "loop", "cap_hit"]) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--glob", required=True, nargs="+")
    ap.add_argument("--arms", nargs="*", default=None, help="restrict / order arms")
    ap.add_argument("--compare", nargs="*", default=[], help="A:B pairs (delta = B - A)")
    ap.add_argument("--out_dir", default="results/p5")
    args = ap.parse_args()
    files = sorted({f for g in args.glob for f in glob.glob(g)})
    if not files:
        raise SystemExit(f"no files match {args.glob}")
    res = summarize(stats.load_jsonl(files), args.compare, args.arms)
    os.makedirs(args.out_dir, exist_ok=True)
    md = to_markdown(args.name, res)
    open(os.path.join(args.out_dir, f"{args.name}.md"), "w").write(md)
    json.dump(res, open(os.path.join(args.out_dir, f"{args.name}.json"), "w"), indent=2)
    print(md)


if __name__ == "__main__":
    main()
