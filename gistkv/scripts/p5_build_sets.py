"""E0 · build the P5 evaluation and training text sets (CPU + network, no GPU).

Writes under gistkv/data/p5/ (the committed pilot set in gistkv/data/ is untouched):
  short_set / long_set / mid_set.jsonl + reference_clips/   full EVALS.md scale (40 long items)
  xl_set.jsonl            ~3,000-word texts (10-20 min of speech) for direct long-session measurement
  train_texts_x3.jsonl    3 consecutive p2 long-train passages joined (~900 words, like the eval items)
and fails loud if any training text shares an 8-gram with any evaluation text.

Usage: python gistkv/scripts/p5_build_sets.py [--n_xl 6] [--skip_full]
"""
import argparse
import json

import _paths
from gistkv.src.eval import data as evdata
from gistkv.src.eval.sets import assign_speakers, concat_consecutive, ngram_overlap

XL_WORDS = (2800, 3300)


def read(p):
    return [json.loads(line) for line in open(p)]


def write(p, rows):
    with open(p, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"[sets] wrote {len(rows)} -> {p}")


def xl_texts(n):
    texts = []
    for bid in evdata.GUTENBERG_IDS:
        sents = evdata._sentences(evdata._clean_gutenberg(evdata._fetch_gutenberg(bid), bid))
        for ctext, _ in evdata._chunk_by_words(sents, *XL_WORDS):
            texts.append(ctext)
            if len(texts) >= n:
                return texts
    raise RuntimeError(f"FAIL-LOUD: only {len(texts)} XL chunks available, need {n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_xl", type=int, default=6)
    ap.add_argument("--skip_full", action="store_true", help="reuse an existing gistkv/data/p5 full set")
    args = ap.parse_args()
    out = _paths.DATA / "p5"
    out.mkdir(parents=True, exist_ok=True)
    if not args.skip_full:
        evdata.build_eval_sets(scale="full", out_dir=str(out))
    long_items = read(out / "long_set.jsonl")
    if len(long_items) != 40:
        raise RuntimeError(f"expected 40 long items, got {len(long_items)}")

    xl = assign_speakers(xl_texts(args.n_xl), long_items, "xl_")
    write(out / "xl_set.jsonl", xl)

    train = concat_consecutive(read(_paths.DATA / "p2" / "long_train_texts.jsonl"), 3, "T")
    write(out / "train_texts_x3.jsonl", train)

    eval_texts = [r["text"] for r in long_items] + [r["text"] for r in read(out / "short_set.jsonl")]
    shared = ngram_overlap([t["text"] for t in train], eval_texts)
    if shared:
        raise RuntimeError(f"FAIL-LOUD: training texts share {shared} 8-grams with the evaluation set")
    print(f"[sets] train/eval 8-gram overlap: 0 ✓  (XL items reuse long-set books by design: "
          f"{ngram_overlap([r['text'] for r in xl], [r['text'] for r in long_items])} shared 8-grams; "
          f"XL is a serving/latency set, never a training set)")


if __name__ == "__main__":
    main()
