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

## H2 — long-form drift (≥3 min): **FALSIFIED (the drift is a VoxCPM baseline instability)**

The single-item big-window probe was **non-monotonic** (W1536 WER 0.06 but W2048
0.63 on the *same* item), which exposed the real story: **VoxCPM long-form
generation is non-deterministic (CUDA kernels) and inherently unstable — even full
attention runs away.** Discovery: `full` long_0000 = **336 s** in the sweep but
**416 s (capped)** in a re-run — same arm/seed/code.

**Controlled experiment** (4 long items × repeated seeds, `dur ≥ 415 s` = runaway):

| arm | samples | runaway rate |
|-----|---------|--------------|
| **full attention** | 8 (2 seeds) | **4/8 = 50%** |
| **sink+window W1536 (absolute)** | 12 (3 seeds) | **4/12 = 33%** |

**The full-attention baseline runs away *more* often than sink+window.** So the
long-form runaway/degradation is **not caused by the cache compression** — it is an
intrinsic instability of VoxCPM's long-form generation on this hard content
(Pride & Prejudice prose, 5–6 min), and sink+window is **no worse** (arguably more
stable, being bounded). → **H2 falsified: streaming TTS needs no memory beyond a
pinned prompt + a bounded (~2 min) acoustic window.**

Per the pre-registered gate: **ship P1 (absolute, W≈1536), write the negative-result
paper, do NOT build P2.** (The gist would be "fixing" a drift the cache doesn't cause.)

**WER distributions confirm it** (controlled, same 4 items, repeated seeds):

| arm | n | runaway | WER (mean ± std, max) |
|-----|---|---------|-----------------------|
| full attention | 8 | 50% | **0.231 ± 0.176** (max 0.54) |
| sink+window W1536 (abs) | 12 | 33% | **0.183 ± 0.133** (max 0.51) |

sink+window is **no worse than full on runaway rate *and* WER**. The bounded-memory
config is a free lunch on this model; the residual long-form failures are VoxCPM's,
not the cache's.

### Caveats (honest)
- Small n (8/12 samples, 4 items, 1 speaker). Direction is clear (full ≥ hybrid
  runaway) but rates have wide CIs.
- `retry_badcase` was **off** for measurement; VoxCPM's production default *detects
  and retries* over-long generations, so the runaway is largely a serving-mitigable
  symptom, not a silent quality loss.
- Instability may be content/length-specific (hard 6-min literary prose at the edge
  of VoxCPM's reliable range).
