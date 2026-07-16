# P4 serving — longer-session concurrency (VoxCPM2, XL text) — INCONCLUSIVE

**Goal.** Strengthen PR #3's growth claim by measuring the full-vs-bounded concurrency win at *longer*
sessions than the ~4-min benchmark (PR #3: bounded 80 vs full 64 = 1.25×). Built a longer text
(`gistkv/data/long_set_xl.jsonl`, 1823 words = long_set items 0+1, ~8-min target) + a `--textfile`
option in `nano_concurrency.py`, and swept full vs bounded on GPU 7 (nanovllm, util 0.08, 11.9 GB pool).

## Result: does not resolve the question (honest)

| N | FULL dur / RTF p95 | BOUNDED W512 dur / RTF p95 |
|---|--------------------|----------------------------|
| 32 | 311 s / 0.263 OK | 488 s / 0.262 OK |
| 48 | 310 s / 0.346 OK | 493 s / 0.343 OK |
| 64 | 315 s / **0.468 OK** | 455 s / **0.417 OK** |
| **max @ RTF≤0.5** | **64** (grid ceiling) | **64** (grid ceiling) |

**Two reasons this is inconclusive, not a clean growth number:**
1. **The N-grid [16–64] never reached the binding point** — both arms are still OK at N=64 (the grid's
   top), so the max-concurrency crossover (where full goes OVER but bounded stays OK, as at 4-min:
   64 vs 80) was **not captured**. Both report "64" only because that's where I stopped. A higher grid
   (e.g. 64–128) is needed to find the actual bind at ~8-min sessions.
2. **Duration confound:** full rendered the XL text in **~310 s**, bounded in **~467 s** — a systematic
   ~50% difference (full appears to rush/truncate this longer text; would need WER to confirm content).
   So the streams are **not duration-matched**, which biases the memory (block) comparison in full's favor
   (shorter audio → fewer blocks).

**The one real signal:** at N=64, bounded's p95 RTF is **0.417 vs full's 0.468** — bounded is faster
*despite generating 50% more audio* — the attention-compute saving (bounded attends sink+window, full
attends all O(t) keys) is clearly larger here than at 4-min. That's consistent with the win growing with
context, but this run does **not** quantify the max-concurrency ratio at longer sessions.

## Honest conclusion
This run **does not confirm** that the concurrency ratio grows with session length — the grid was too low
to find the bind and full's shorter rendering confounds it. The per-stream RTF advantage of bounded (faster
with more audio) is the credible directional signal. A clean number needs a **higher-N, duration-matched**
sweep (cap both arms to the same generated length; sweep N ≈ 64–128). Flagged as follow-up rather than
overclaimed. PR #3's ~4-min 1.25× remains the honest measured headline.
