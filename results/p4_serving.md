# P4 serving — VoxCPM2 real-server concurrency (nanovllm, measured)

**Task (#12).** Port GistKV bounded-KV to VoxCPM2 in the real paged-KV continuous-batching server
(nanovllm-voxcpm) and measure max concurrent streams full vs bounded — the production-stack number
(v1's 478-vs-260 equivalent).

## Port (small — the eviction machinery is shared)

nanovllm-voxcpm already dispatches `voxcpm2` → `VoxCPM2ServerPool`. The bounded-KV eviction
(`Sequence.sink_blocks/window_blocks`, `scheduler.evict_middle`, `block_manager`,
`prepare_decode_context` context_lens shrink, shared paged `Attention`) is **shared across v1/v2**;
the only per-model site was the ~4-line `GISTKV_WINDOW` arm, added to `voxcpm2/engine.py`.

**Validated:** the nanovllm bounded block-eviction path produces valid speech on v2 —
WER **0.079** (bounded W512) vs **0.024** (full) on the long benchmark, not garbage.

## Measured concurrency (long benchmark, ~4-min sessions, util 0.07 → 11.1 GB pool)

Two N-grids agree (full max 64; bounded max in [80, 88)). Finer grid:

| arm | max concurrency @ RTF≤0.5 | N=80: p50 / p95 RTF |
|-----|---------------------------|---------------------|
| full attention | **64 streams** | 0.455 / **0.595** (OVER — wide tail) |
| bounded W512 | **80 streams** | 0.483 / **0.489** (OK — tight) |

**Bounded admits 80 vs full 64 = 1.25×**, via two effects that both grow with context length:
1. **Memory** — fewer blocks/stream (sink+W vs O(t)) → more streams fit the pool.
2. **Attention compute** — bounded attends over sink+window, full over all O(t) keys, so bounded
   decodes faster (at N=64: bounded RTF 0.413 vs full 0.476, ~13% faster).

**The p95 story is the stronger one:** under pool pressure full's tail degrades (N=72 p95 0.544 ≫
p50 0.456 — streams queue for blocks), while bounded stays flat (0.472 ≈ 0.466). Bounded KV gives
**predictable latency under load**, not just more streams.

## Honest framing
- The ratio is **modest here** (1.25×, 80 vs 64 on the finer N grid; this line read 1.13× from the earlier
  N grid until corrected on 2026-11-03) vs v1's 1.84×, because (a) v2's per-stream KV is 4.8× bigger so
  compute and memory limits bind close together (~64–72), and (b) the long benchmark's text sink
  (~1172 patches) dominates, capping the block ratio.
- **It grows with session length** (both mechanisms scale with context) and with a smaller text prompt
  — geometry projects 2.6–14× for long calls / short prompts (`results/p4_concurrency.md`).
- On a **fat pool it's compute-bound** (an earlier util-0.10 sweep gave full = bounded = 64): the win
  is a memory-bound-regime win (memory-constrained / high-density serving), consistent with the whole
  project's finding.

_Note: a max_gen 3000 sweep did not lengthen the sessions — the benchmark text caps generation at
~238 s regardless — so both grids measure ~4-min sessions. The growth-with-length claim rests on the
geometry (`results/p4_concurrency.md`), which would need a longer *text* to measure directly._
