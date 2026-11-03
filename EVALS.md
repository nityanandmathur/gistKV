# EVALS.md — Metric definitions and pre-registered bands

Every number reported anywhere in this project must trace to a definition here.
If a metric needs changing, change it *here first*, log it in DEVIATIONS.md,
and rerun all arms.

---

## Data (fixed before P0, never changed)

- **Short set (≤30s):** 200 utterances. 100 English (LibriTTS-R test-clean
  texts), 100 Hindi or in-domain if a multilingual claim is wanted — otherwise
  200 English. 20 reference speakers (10 per gender), 10 utterances each.
- **Long set:** 40 items of ~5 min continuous text (public-domain audiobook
  chapters, cleaned). Same 20 reference speakers, 2 items each.
- **Mid set:** the first ~1 min of each long item (prefix), for the 1-min
  duration point — so 1-min and 5-min points share text and are comparable.
- Reference audio: 6–10s clips, fixed files, hashes logged.
- Seeds: generation seed = hash(item_id) so every arm sees identical noise.

## Serving benchmarks

- **RTF:** wall-clock generation time / audio duration, measured per stream
  under load (not solo). Target operating point: RTF ≤ 0.3.
- **Max concurrency:** largest N such that ≥95% of N simultaneous streams hold
  RTF ≤ 0.3 for the full session. Binary search over N, 3 trials, report min.
  Session lengths {10s, 1min, 5min}; one B200; batching scheme fixed in P0.
- **Per-stream memory:** allocator-reported KV bytes for one stream sampled
  every 5s of generated audio; report the curve and its slope after warm-up.
- **Latency-vs-position:** p50/p95 decode-step time in 10s buckets of position.
  Flatness ratio = p95(last bucket)/p95(first bucket after warm-up).

## Quality grid (all durations, all arms)

- **WER:** Whisper large-v3 transcription vs. input text, standard text norm.
  For long items, computed per 30s segment then pooled, so segment-level
  failures are visible.
- **Speaker similarity:** cosine sim of WavLM-base+ speaker embeddings
  (the exact checkpoint used in prior Lightning evals — pin it) between
  generated audio and reference clip.
  - `spksim_avg`: over the whole utterance.
  - `spksim_late`: over the LAST 30s only (the drift-sensitive number).
  - `spksim_curve`: per-30s-segment values (the drift curve).
- **SIG-MOS:** pinned DNSMOS/SIGMOS model, per-30s segment, pooled + curve.
- **Prosody consistency (drift proxies):** per-30s segment: mean/σ of log-F0
  (voiced frames, per-speaker z-scored), speaking rate (syllables/s from
  forced alignment), mean RMS energy. Drift statistic per feature = |segment
  mean(last 30s) − segment mean(first 30s after warm-up)|, averaged over items.
- **A/B win-rate:** side-by-side human pref (or pinned MOS-predictor proxy if
  human budget is deferred) on 60 short items; 5 raters/item if human.

## Boundary metric

- Log eviction event timestamps. For each event, compute spectral flux and
  F0 discontinuity in a ±100ms window; compare the distribution *at* events vs.
  a matched random-timestamp control. Report effect size + a targeted listening
  check on the 10 worst events.

## Drift-gap recovery (H3's headline number)

For metric m ∈ {spksim_late, each prosody drift statistic}:

```
recovery(m) = (m_P1 − m_P2) / (m_P1 − m_P0)
```

with signs oriented so larger = better recovery, computed on the long set,
bootstrap CI over items (1,000 resamples). H3 passes if the *primary* metric
(spksim_late) recovers ≥70% with CI excluding 30%, and no other quality metric
regresses out of band.

## Pre-registered bands (H1 "quality-neutral")

| Metric              | Band vs. full attention        |
|---------------------|--------------------------------|
| WER                 | Δ ≤ +0.3 abs                   |
| spksim_avg          | Δ ≤ −0.005                     |
| SIG-MOS             | Δ ≤ −0.05                      |
| A/B win-rate        | within 45–55%                  |
| Concurrency         | ≥ 2× (H1) / ≥ 3× (G1 stretch)  |

H2 "drift present" = spksim_late or ≥2 prosody drift statistics outside the
band at 5 min while the 10s point is fully in-band.

## Reporting rules

- Every figure from a script; every table from metrics.json.
- Report per-arm sample audio (fixed 6 items) in results/<run>/samples/.
- Negative results reported with the same completeness as positive ones.

## P5 statistics (VoxCPM2 paper protocol, added 2026-11-03)

Used by `gistkv/src/eval/stats.py`, `runaway.py`, `utmos.py`, `listening.py` and
`gistkv/scripts/p5_*`. Pre-registered here before any P5 run.

- **Unit of evidence:** one generation = (arm, item, seed). Every arm runs the same
  items × seeds (`p5_summarize.py` prints a coverage report; unmatched pairs are
  listed, never silently dropped). Primary set: the full 40-item long set, 3 seeds
  per item (120 generations per arm). Generation seed = `seed_for(item_id) + seed`.
- **Confidence intervals:** 95% percentile CI from a 2,000-resample **cluster
  bootstrap over items** (all seeds of a resampled item are kept). With a single
  item the CI falls back to i.i.d. resampling of generations and is labeled so.
- **Headline WER statistics:** mean, median and **p90** WER per arm, each with CI.
- **Runaway rate:** fraction of generations that hit the `max_len` cap **or** have
  WER > 0.5. Reported with CI. (v1's "dur ≥ 415 s" rule is the cap case of this.)
- **Failure class** (diagnostic, `runaway.classify_failure`): `cap_hit` → `loop`
  (ASR-hypothesis 4-gram repetition rate > 0.30) → `drift` (WER > 0.5) → `ok`.
- **Paired comparison:** for arms A, B, delta = B − A on generations matched by
  (item, seed); mean delta with item-cluster CI, fraction of pairs where B is
  better, exact two-sided sign test (ties excluded).
- **Length guard:** optional `max_len = ceil(ratio × expected patches)`, expected
  patches = words / words_per_s × patches_per_s (words_per_s measured from the
  full-attention arm's median). Reported as its own arm, never mixed in silently.
- **UTMOS:** pinned SpeechMOS `utmos22_strong` (PINS.json["utmos"]), per 10 s chunk,
  averaged; per-chunk curve kept for drift plots.
- **CMOS (human):** blinded A/B on 20 s excerpts centred at 75% of each clip,
  −3..+3 scale (positive = right better), side randomized per pair; CMOS of B over
  A with pair-cluster CI + sign test. Target: 30 items × 10 raters per comparison.
- **Pass bands for "gist tames the tail" (v2):** gist arm runaway rate ≤ full's
  (CI overlap allowed) **and** paired mean ΔWER(gist − same-window bounded) < 0
  with CI excluding 0. "Matches full" = paired ΔWER(gist − full) CI includes 0
  and upper bound ≤ +0.02.
