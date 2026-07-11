"""GistKV — FIXED evaluation-set builder (EVALS.md §Data, English-only).

Builds, from *real* corpora only (never fabricated):

  reference_clips/spk_<id>_<gender>.wav  6-10s real speaker clips, 16kHz mono.
  short_set.jsonl  short (<=30s) items: real LibriTTS-R transcript passages.
  long_set.jsonl   ~5-min public-domain audiobook prose (Project Gutenberg).
  mid_set.jsonl    the first ~1 min prefix of each long item (shared opening).
  manifest.json    counts, seed scheme, per-clip/per-text SHA256, provenance.

Speakers: 20 test-clean readers, gender-balanced 10 male / 10 female
(gender from LibriSpeech SPEAKERS.TXT; reader_id == LibriTTS-R speaker_id).

Geometry (gistkv/configs/p0_baseline.yaml): 16 kHz, 12.5 patches/s, ~150 wpm.

FAIL-LOUD (EVALS Rule 12): if a corpus will not download we print the real
error and try the fallback; we never fabricate audio or transcripts.
"""
import os, re, io, json, sys, time, hashlib, tarfile, urllib.request

import numpy as np
import soundfile as sf
import librosa

# ---------------------------------------------------------------------------
# geometry / pins (p0_baseline.yaml)
# ---------------------------------------------------------------------------
SR = 16000                    # audio.sample_rate
WPM = 150.0                   # ~150 wpm speech (task pin) — for duration estimates
REF_MIN_S, REF_MAX_S = 6.0, 10.0
SHORT_WORDS = (40, 55)        # ~40-55 words, roughly <=30s speech
LONG_WORDS = (900, 1100)      # ~5-min audiobook chunk (task pin)
MID_WORDS = (150, 200)        # first ~1 min prefix

# corpora
LIBRITTS_REPO = "blabble-io/libritts_r"
LIBRITTS_REVISION = "0d1718db351207d5a493135a62d5ed8cc4733830"
LIBRITTS_CONFIG, LIBRITTS_SPLIT = "clean", "test.clean"
LIBRISPEECH_REPO = "openslr/librispeech_asr"          # fallback
GUTENBERG_IDS = [1342, 11, 1661]  # Pride & Prejudice, Alice, Sherlock Holmes
# Narrative-body anchors: first sentence of the actual prose, so we skip the
# title page / contents / preface front-matter (kept identical & reproducible).
GUTENBERG_BODY_START = {
    1342: "It is a truth universally acknowledged",
    11: "Alice was beginning to get very tired",
    1661: "To Sherlock Holmes she is always",
}
# LibriSpeech reader gender table, shipped inside openslr resources/12 metadata.
SPEAKERS_TAR_URL = "https://www.openslr.org/resources/12/raw-metadata.tar.gz"
SPEAKERS_TAR_MEMBER = "LibriSpeech/SPEAKERS.TXT"

CACHE = os.environ.get(
    "GISTKV_CACHE", os.path.join(os.environ.get("HF_HOME", "/tmp"), "gistkv_meta")
)

SCALES = {
    # per EVALS.md §Data: full = 200 short / 40 long; pilot = a 10% smoke slice.
    "pilot": {"n_short": 20, "n_long": 4, "short_per_spk": 1},
    "full":  {"n_short": 200, "n_long": 40, "short_per_spk": 10},
}
N_SPEAKERS = 20


def seed_for(item_id: str) -> int:
    """Generation seed = hash(item_id) (EVALS.md §Data) so every arm sees
    identical noise for the same item."""
    return int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# gender metadata (real, from LibriSpeech SPEAKERS.TXT)
# ---------------------------------------------------------------------------
def _load_gender_map() -> dict:
    """reader_id -> 'male'/'female' for the test-clean subset. FAIL-LOUD."""
    os.makedirs(CACHE, exist_ok=True)
    tar_path = os.path.join(CACHE, "raw-metadata.tar.gz")
    if not os.path.exists(tar_path):
        print(f"[gender] downloading {SPEAKERS_TAR_URL}", flush=True)
        urllib.request.urlretrieve(SPEAKERS_TAR_URL, tar_path)
    with tarfile.open(tar_path, "r:gz") as tf:
        raw = tf.extractfile(SPEAKERS_TAR_MEMBER).read().decode("utf-8")
    gmap = {}
    for line in raw.splitlines():
        if line.startswith(";") or not line.strip():
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 3:
            continue
        rid, sex, subset = parts[0], parts[1], parts[2]
        if subset == "test-clean":
            gmap[rid] = {"M": "male", "F": "female"}[sex]
    if not gmap:
        raise RuntimeError("SPEAKERS.TXT parsed but no test-clean readers found")
    return gmap


# ---------------------------------------------------------------------------
# corpus streaming (primary LibriTTS-R, fallback LibriSpeech)
# ---------------------------------------------------------------------------
def _stream_libritts():
    from datasets import load_dataset
    ds = load_dataset(LIBRITTS_REPO, LIBRITTS_CONFIG, split=LIBRITTS_SPLIT,
                      streaming=True, revision=LIBRITTS_REVISION)
    for ex in ds:
        yield {
            "array": np.asarray(ex["audio"]["array"], dtype=np.float32),
            "sr": int(ex["audio"]["sampling_rate"]),
            "text": ex["text_normalized"].strip(),
            "speaker_id": str(ex["speaker_id"]),
        }


def _stream_librispeech():
    from datasets import load_dataset
    ds = load_dataset(LIBRISPEECH_REPO, "clean", split="test", streaming=True)
    for ex in ds:
        # LibriSpeech transcripts are upper-case; restore sentence case for display.
        t = ex["text"].strip().lower()
        t = t[:1].upper() + t[1:] if t else t
        yield {
            "array": np.asarray(ex["audio"]["array"], dtype=np.float32),
            "sr": int(ex["audio"]["sampling_rate"]),
            "text": t,
            "speaker_id": str(ex["speaker_id"]),
        }


def _corpus_stream():
    """Yield (source_name, generator). Try LibriTTS-R, fall back to LibriSpeech,
    printing the real error (Rule 12)."""
    try:
        gen = _stream_libritts()
        first = next(gen)  # force the load / download to fail here if it will

        def chained():
            yield first
            yield from gen
        return "libritts_r", chained()
    except Exception as e:  # noqa: BLE001 — surface the true error
        print(f"[corpus] LibriTTS-R FAILED: {type(e).__name__}: {e}", flush=True)
        print("[corpus] falling back to LibriSpeech test-clean", flush=True)
        gen = _stream_librispeech()
        first = next(gen)

        def chained():
            yield first
            yield from gen
        return "librispeech_asr", chained()


# ---------------------------------------------------------------------------
# text packing
# ---------------------------------------------------------------------------
def _nwords(s: str) -> int:
    return len(s.split())


def _pack_passages(texts, n_needed, lo, hi):
    """Greedily join consecutive corpus transcripts into >=lo-word passages
    (real sentences kept intact). Returns up to n_needed passages."""
    out, buf, wc = [], [], 0
    for t in texts:
        buf.append(t)
        wc += _nwords(t)
        if wc >= lo:
            out.append(" ".join(buf))
            buf, wc = [], 0
            if len(out) >= n_needed:
                break
    return out


# ---------------------------------------------------------------------------
# speaker collection (ref clips + short-text pool) in one streaming pass
# ---------------------------------------------------------------------------
def _build_ref(utts):
    """Concatenate consecutive utterances until >=REF_MIN_S, trim to REF_MAX_S.
    Returns (samples, n_utts_consumed) or (None, k) if not yet enough audio."""
    acc, k = [], 0
    total = 0.0
    for arr, _ in utts:
        acc.append(arr)
        k += 1
        total += len(arr) / SR
        if total >= REF_MIN_S:
            sig = np.concatenate(acc)
            if len(sig) > int(REF_MAX_S * SR):
                sig = sig[: int(REF_MAX_S * SR)]
            return sig, k
    return None, len(utts)


def collect_speakers(short_per_spk):
    """Stream the corpus once; return {sid: {gender, ref_samples, ref_dur,
    passages}} for the first 10 male + 10 female test-clean readers that yield
    a valid ref clip + enough short-text passages."""
    gmap = _load_gender_map()
    source, stream = _corpus_stream()
    print(f"[collect] source={source} target=10M/10F short_per_spk={short_per_spk}",
          flush=True)

    MAX_UTTS = 160
    buffers, done = {}, {}          # sid -> list[(arr,text)] ; sid -> record
    ready = {"male": [], "female": []}
    seen = 0

    for ex in stream:
        seen += 1
        sid = ex["speaker_id"]
        g = gmap.get(sid)
        if g is None or sid in done:
            continue
        if len(ready[g]) >= 10 and sid not in buffers:
            continue  # this gender is full and we haven't started this speaker
        arr = ex["array"]
        if ex["sr"] != SR:
            arr = librosa.resample(arr, orig_sr=ex["sr"], target_sr=SR)
        b = buffers.setdefault(sid, [])
        b.append((arr, ex["text"]))

        ref, k = _build_ref(b)
        if ref is not None:
            passages = _pack_passages([t for _, t in b[k:]], short_per_spk,
                                      *SHORT_WORDS)
            if len(passages) >= short_per_spk:
                done[sid] = {
                    "gender": g,
                    "ref_samples": ref,
                    "ref_dur": len(ref) / SR,
                    "passages": passages,
                }
                ready[g].append(sid)
                del buffers[sid]
                print(f"[collect] ready {sid} ({g}) "
                      f"ref={done[sid]['ref_dur']:.2f}s "
                      f"[{len(ready['male'])}M/{len(ready['female'])}F]", flush=True)
                if len(ready["male"]) >= 10 and len(ready["female"]) >= 10:
                    break
                continue
        if len(b) >= MAX_UTTS:      # speaker can't be served — drop it
            del buffers[sid]
            done[sid] = None
            print(f"[collect] dropped {sid} ({g}) — insufficient contiguous data",
                  flush=True)

    have = {"male": len(ready["male"]), "female": len(ready["female"])}
    if have["male"] < 10 or have["female"] < 10:
        raise RuntimeError(
            f"FAIL-LOUD: only {have} speakers collected from {source} after "
            f"{seen} utts; cannot build gender-balanced 10/10 set")
    result = {sid: done[sid] for sid in ready["male"][:10] + ready["female"][:10]}
    return source, result


# ---------------------------------------------------------------------------
# Gutenberg long/mid text
# ---------------------------------------------------------------------------
_START = re.compile(r"\*\*\* *START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*",
                    re.IGNORECASE | re.DOTALL)
_END = re.compile(r"\*\*\* *END OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*",
                  re.IGNORECASE | re.DOTALL)
_SENT = re.compile(r'[^.!?]*[.!?]+["\')\]]*')


def _fetch_gutenberg(book_id: int) -> str:
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"g_{book_id}.txt")
    if not os.path.exists(path):
        url = f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt"
        print(f"[gutenberg] downloading {url}", flush=True)
        urllib.request.urlretrieve(url, path)
    return open(path, encoding="utf-8").read()


_BRACKET = re.compile(r"\[[^\[\]]*\]")                       # [Illustration: ...]
_HEADING = re.compile(r"\b(CHAPTER|ADVENTURE)\s+[IVXLC]+\.?", re.IGNORECASE)


def _clean_gutenberg(raw: str, book_id: int) -> str:
    m1, m2 = _START.search(raw), _END.search(raw)
    body = raw[m1.end(): m2.start()] if (m1 and m2) else raw
    prev = None
    while prev != body:                          # strip illustration/editorial []
        prev, body = body, _BRACKET.sub(" ", body)
    body = body.replace("_", "")                 # italics markers
    body = re.sub(r"\s+", " ", body).strip()     # collapse newlines/whitespace
    anchor = GUTENBERG_BODY_START.get(book_id)   # skip front-matter to the prose
    if anchor and anchor in body:
        body = body[body.index(anchor):]
    body = _HEADING.sub(" ", body)               # drop inline chapter headings
    return re.sub(r"\s+", " ", body).strip()


def _sentences(text: str):
    return [s.strip() for s in _SENT.findall(text) if s.strip()]


def _chunk_by_words(sentences, lo, hi):
    """Sentence-bounded chunks with word count in [lo, hi]. Trailing partial
    (<lo) chunk is dropped. Returns list of (chunk_text, list_of_sentences)."""
    chunks, buf, wc = [], [], 0
    for s in sentences:
        buf.append(s)
        wc += _nwords(s)
        if wc >= lo:
            chunks.append((" ".join(buf), list(buf)))
            buf, wc = [], 0
    return chunks


def _mid_prefix(sentences, lo, hi):
    """Leading sentences totalling >=lo words -> exact opening prefix."""
    buf, wc = [], 0
    for s in sentences:
        buf.append(s)
        wc += _nwords(s)
        if wc >= lo:
            break
    return " ".join(buf)


def build_long_chunks(n_needed):
    """Pool sentence-bounded ~1000-word chunks across the Gutenberg books."""
    chunks, prov = [], []
    for bid in GUTENBERG_IDS:
        sents = _sentences(_clean_gutenberg(_fetch_gutenberg(bid), bid))
        for ctext, csents in _chunk_by_words(sents, *LONG_WORDS):
            chunks.append((bid, ctext, csents))
            if len(chunks) >= n_needed:
                return chunks
    if len(chunks) < n_needed:
        raise RuntimeError(
            f"FAIL-LOUD: only {len(chunks)} long chunks from Gutenberg "
            f"{GUTENBERG_IDS}; need {n_needed}")
    return chunks


# ---------------------------------------------------------------------------
# main builder
# ---------------------------------------------------------------------------
def build_eval_sets(scale="pilot", out_dir="gistkv/data"):
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {list(SCALES)}")
    cfg = SCALES[scale]
    out_dir = os.path.abspath(out_dir)
    ref_dir = os.path.join(out_dir, "reference_clips")
    os.makedirs(ref_dir, exist_ok=True)
    t0 = time.time()

    # --- speakers: ref clips + short-text pool -----------------------------
    source, spk = collect_speakers(cfg["short_per_spk"])
    # deterministic ordering: sort each gender by numeric id, then interleave F,M
    females = sorted([s for s in spk if spk[s]["gender"] == "female"], key=int)
    males = sorted([s for s in spk if spk[s]["gender"] == "male"], key=int)
    ordered = [x for pair in zip(females, males) for x in pair]  # F,M,F,M,...
    assert len(ordered) == N_SPEAKERS, f"expected {N_SPEAKERS} speakers"

    ref_meta = {}   # sid -> {path, rel, gender, dur, sha256}
    for sid in ordered:
        g = spk[sid]["gender"]
        rel = os.path.join("reference_clips", f"spk_{sid}_{g}.wav")
        path = os.path.join(out_dir, rel)
        sf.write(path, spk[sid]["ref_samples"], SR, subtype="PCM_16")
        info = sf.info(path)
        dur = info.frames / info.samplerate
        assert REF_MIN_S <= dur <= REF_MAX_S, \
            f"ref clip {sid} dur {dur:.3f}s outside [{REF_MIN_S},{REF_MAX_S}]"
        ref_meta[sid] = {
            "rel": rel, "path": path, "gender": g, "dur_s": round(dur, 3),
            "sha256": _sha256_bytes(open(path, "rb").read()),
        }

    # --- short set ---------------------------------------------------------
    short_items = []
    for i in range(cfg["n_short"]):
        sid = ordered[i % N_SPEAKERS]
        passage = spk[sid]["passages"][i // N_SPEAKERS]
        short_items.append({
            "item_id": f"short_{i:04d}",
            "text": passage,
            "speaker_id": sid,
            "ref_clip": ref_meta[sid]["rel"],
            "gender": spk[sid]["gender"],
        })

    # --- long + mid sets ---------------------------------------------------
    chunks = build_long_chunks(cfg["n_long"])
    long_items, mid_items, long_prov = [], [], []
    for i, (bid, ctext, csents) in enumerate(chunks):
        sid = ordered[i % N_SPEAKERS]
        long_id = f"long_{i:04d}"
        mid_text = _mid_prefix(csents, *MID_WORDS)
        assert ctext.startswith(mid_text), "mid must be an exact prefix of long"
        base = {"speaker_id": sid, "ref_clip": ref_meta[sid]["rel"],
                "gender": spk[sid]["gender"]}
        long_items.append({"item_id": long_id, "text": ctext, **base})
        mid_items.append({"item_id": f"mid_{i:04d}", "text": mid_text, **base})
        long_prov.append({"item_id": long_id, "gutenberg_id": bid,
                          "words": _nwords(ctext), "mid_words": _nwords(mid_text)})

    # --- write jsonl -------------------------------------------------------
    def _write_jsonl(name, items):
        with open(os.path.join(out_dir, name), "w") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    _write_jsonl("short_set.jsonl", short_items)
    _write_jsonl("long_set.jsonl", long_items)
    _write_jsonl("mid_set.jsonl", mid_items)

    # --- manifest ----------------------------------------------------------
    def _text_shas(items):
        return {it["item_id"]: _sha256_text(it["text"]) for it in items}

    manifest = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scale": scale,
        "language": "en",
        "seed_scheme": "seed_for(item_id) = int(sha256(item_id)[:8], 16)",
        "geometry": {"sample_rate": SR, "patches_per_second": 12.5, "wpm": WPM},
        "counts": {"speakers": N_SPEAKERS,
                   "short": len(short_items), "long": len(long_items),
                   "mid": len(mid_items), "reference_clips": len(ref_meta)},
        "gender_balance": {"male": sum(1 for s in ordered if spk[s]["gender"] == "male"),
                           "female": sum(1 for s in ordered if spk[s]["gender"] == "female")},
        "provenance": {
            "speaker_audio": {
                "hf_dataset": (LIBRITTS_REPO if source == "libritts_r"
                               else LIBRISPEECH_REPO),
                "used_source": source,
                "hf_revision": (LIBRITTS_REVISION if source == "libritts_r"
                                else "latest-main"),
                "config": LIBRITTS_CONFIG, "split": LIBRITTS_SPLIT,
            },
            "gender_table": {
                "url": SPEAKERS_TAR_URL, "member": SPEAKERS_TAR_MEMBER,
                "tar_sha256": _sha256_bytes(
                    open(os.path.join(CACHE, "raw-metadata.tar.gz"), "rb").read()),
            },
            "long_text": {"source": "project_gutenberg",
                          "gutenberg_ids": GUTENBERG_IDS,
                          "url_template": "https://www.gutenberg.org/files/{id}/{id}-0.txt"},
        },
        "reference_clips": {sid: {"file": m["rel"], "gender": m["gender"],
                                  "dur_s": m["dur_s"], "sha256": m["sha256"]}
                            for sid, m in ref_meta.items()},
        "speaker_order": ordered,
        "long_provenance": long_prov,
        "text_sha256": {"short": _text_shas(short_items),
                        "long": _text_shas(long_items),
                        "mid": _text_shas(mid_items)},
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"[build] scale={scale} source={source} "
          f"speakers={len(ref_meta)} short={len(short_items)} "
          f"long={len(long_items)} mid={len(mid_items)} "
          f"in {time.time()-t0:.1f}s", flush=True)
    return manifest


if __name__ == "__main__":
    scale = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    build_eval_sets(scale=scale, out_dir="gistkv/data")
