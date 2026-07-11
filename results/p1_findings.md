# P1 — Sink + sliding window (training-free): findings

Pilot eval, English-only, VoxCPM-0.5B. Arms: `full` (stock) vs `sink_window`
(W ∈ {256,512,1024,1536,2048}) in two position modes (`compact` = StreamingLLM
re-index; `absolute` = retained keys keep true positions). Cache surgery verified
exactly equal to full attention when W ≥ len (max err 6.7e-6).

## Serving (the win is memory, not latency)

- **Memory (G2 ✅):** full KV grows **0.192 MB/s → 61 MB @ 5 min**; sink+window is
  **flat** at 7–19 MB (slope 0). Occupancy is deterministic geometry, validated
  against measured endpoints.
- **Concurrency by KV (G1):** W256 **8.2×**, W512 **5.4×**, W1024 **3.2×** more
  streams than full (meets the ≥3× stretch).
- **Latency (G3):** full-attention p95 decode-step time is **flat over 5 min**
  (0.984× last/first, ~49 ms/step). VoxCPM is **diffusion-head-bound**, so the
  backbone-attention growth is negligible — *latency creep is not the problem here,
  memory is.* An honest nuance for the paper.

## H1 — short-form neutrality (≤30 s): ✅ (modulo a bf16 floor)

- ΔWER = **0.0 pp** (identical transcription).
- Δspksim_avg = **−0.006**, *identical across W256/W512/W1024* — i.e. it is the
  bf16 hybrid-code-path floor, **not** an eviction effect (W512/W1024 barely evict
  on 10 s clips yet show the same delta). SIG-MOS −0.038 (in band).
- Verdict: **short-form is quality-neutral**; the tiny spksim gap is numerical.

## Mid (1 min)

- `compact` W256 **rambles ~2×** (100 s for a 50 s item); W512/W1024 fine.
- `absolute` **fixes W256** (52 s) — absolute positions extend the good regime.

## Position geometry matters (a real finding)

At W512 on a 5-min item: `compact` WER **1.45** (collapses into a repetition
death-spiral — "image of his image of his…"), `absolute` WER **0.49** (semantic
drift, not a tight loop). **Absolute-position windowing is strictly better** — it
preserves VoxCPM's text→audio RoPE phase. All arms *start* correct; only the tail
degrades (see `results/p1_pilot/diag_transcripts.txt`), so this is genuine
information-loss drift, not a stop-token bug.

## H2 — long-form drift (≥3 min): **verdict pending 4-item longcheck**

Single-item probe (`absolute`, long_0000): W1024 stops at 344 s; **W1536 WER 0.061
(coherent + stops!)**; but W2048 WER 0.626 on the *same* item — **non-monotonic →
high variance on n=1**. Running a 4-item longcheck (W1024/1536/2048, absolute) with
per-item WER + speaker-sim to decide:

- **If a large absolute window is consistently coherent** → H2 largely *falsified*:
  streaming TTS needs a pinned prompt + a bounded (~2 min) acoustic window, no
  unbounded memory. → **Ship P1 (absolute, W≈1536), negative-result paper. No P2.**
- **If it stays high-variance / fails** → H2 *confirmed*: long-range acoustic
  information is genuinely lost at eviction → **proceed to P2 (query-readable gist)**.

(Filled in once `results/p1_longcheck/longcheck_eval.json` lands.)
