"""Tail diagnostics: classify bad generations and bound them with a length guard.

The v2 frontier's open problem is the TAIL (a few seeds degrade badly). Before trying
to fix it we need to know what the bad runs are. Two cheap, model-free signals:

- `repetition_rate(hyp)`: fraction of word n-grams in the ASR hypothesis that repeat
  an earlier n-gram. Looping speech ("image of his image of his ...") scores high.
- `duration_ratio`: generated duration vs the duration the text should take.

`classify_failure` combines them with WER into ok / cap_hit / loop / drift (EVALS.md).

`length_guard_max_len` is the deployable mitigation: cap generation at a multiple of
the expected length for the text, so a runaway cannot run to the global max_len.
"""
import math

LOOP_REP_RATE = 0.30   # EVALS.md: hypothesis 4-gram repetition above this = loop
DRIFT_WER = 0.5        # EVALS.md: WER above this (without a loop) = drift


def repetition_rate(hyp: str, n: int = 4) -> float:
    words = hyp.split()
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    if not grams:
        return 0.0
    seen, rep = set(), 0
    for g in grams:
        if g in seen:
            rep += 1
        seen.add(g)
    return rep / len(grams)


def duration_ratio(dur_s: float, n_words: int, words_per_s: float) -> float:
    if n_words <= 0 or words_per_s <= 0:
        raise ValueError("duration_ratio needs n_words > 0 and words_per_s > 0")
    return dur_s / (n_words / words_per_s)


def classify_failure(rec: dict, loop_rep=LOOP_REP_RATE, drift_wer=DRIFT_WER) -> str:
    """One label per generation record: 'cap_hit' > 'loop' > 'drift' > 'ok'."""
    if rec.get("hit_cap", False):
        return "cap_hit"
    if repetition_rate(rec.get("hyp", "")) > loop_rep:
        return "loop"
    if float(rec["wer"]) > drift_wer:
        return "drift"
    return "ok"


def length_guard_max_len(n_words: int, patches_per_s: float, words_per_s: float,
                         ratio: float, floor: int = 64) -> int:
    """max_len (in patches) = ratio x the expected patch count for `n_words`."""
    if ratio <= 1.0:
        raise ValueError("ratio must exceed 1.0 (it is a multiple of the expected length)")
    expected = n_words / words_per_s * patches_per_s
    return max(floor, int(math.ceil(ratio * expected)))
