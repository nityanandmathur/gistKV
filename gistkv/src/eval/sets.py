"""P5 set construction helpers (pure Python, CPU-testable).

- concat_consecutive: longer training texts by joining k consecutive passages
  (the p2 long-train passages are ~300 words; the eval items are ~900-1100).
- ngram_overlap: shared word n-grams between two text collections. Training texts
  must share none with evaluation texts (fail loud in the builder).
- assign_speakers: cycle reference speakers over new items (XL set).
"""


def concat_consecutive(rows, k, prefix):
    """[{id,text}] -> [{id,text}] joining k consecutive rows; a trailing partial group is dropped."""
    if k < 1:
        raise ValueError("k must be >= 1")
    out = []
    for g in range(len(rows) // k):
        grp = rows[g * k:(g + 1) * k]
        out.append({"id": f"{prefix}{g:04d}", "text": " ".join(r["text"].strip() for r in grp),
                    "sources": [r["id"] for r in grp]})
    return out


def _grams(text, n):
    w = text.lower().split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def ngram_overlap(texts_a, texts_b, n=8):
    """Number of distinct word n-grams that occur in both collections."""
    a = set().union(*(_grams(t, n) for t in texts_a)) if texts_a else set()
    b = set().union(*(_grams(t, n) for t in texts_b)) if texts_b else set()
    return len(a & b)


def assign_speakers(texts, speaker_rows, prefix):
    """Give each new text a reference speaker, cycling through `speaker_rows` (eval items)."""
    if not speaker_rows:
        raise ValueError("need at least one speaker row")
    out = []
    for i, t in enumerate(texts):
        s = speaker_rows[i % len(speaker_rows)]
        out.append({"item_id": f"{prefix}{i:04d}", "text": t, "speaker_id": s["speaker_id"],
                    "ref_clip": s["ref_clip"], "gender": s["gender"]})
    return out
