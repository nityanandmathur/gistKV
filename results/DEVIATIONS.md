# DEVIATIONS log

Pre-registration only works if deviations are visible (task.md global rule #4).
One line + reason each.

- **2026-07-11 — VoxCPM already ships a KV cache.** task.md §P0.1 said the official
  repo has no KV caching and pointed to `nanovllm-voxcpm`. The pip package
  `voxcpm==2.0.3` *does* include `StaticKVCache` + a single-step decode path
  (`modules/minicpm4/{cache,model}.py`). Reason/decision: build the P1/P2 surgery
  on this native path (full attention-level control) instead of nanovllm;
  nanovllm deferred to P3 for the production concurrency number (confirmed with
  Nityanand 2026-07-11).

- **2026-07-11 — Two backbones, not one.** VoxCPM v1 has `base_lm` (24 layers) and
  a `residual_lm` (6 layers), each with its own KV cache. The cache surgery is
  applied to both. task.md/index.html describe "the backbone" singular; the memory
  math and the sink/window/gist all cover both.

- **2026-07-11 — Language scope: English-only.** EVALS.md allowed 100 Hindi;
  VoxCPM's Hindi support is unverified. Confirmed English-only (200 EN) with
  Nityanand to keep the pre-registered set clean and comparable.

- **2026-07-11 — `max_length` bumped for 5-min.** Default `max_length=4096` patches
  = 327 s but text tokens share the cache; full 5-min needs ~5120. Bumped
  identically for all arms (a confound only if done inconsistently — it isn't).

- **2026-07-11 — Memory measured as occupied KV, not allocator bytes.** VoxCPM's
  `StaticKVCache` preallocates `max_length`, so `cuda.memory_allocated` is flat and
  hides the O(t) growth. `bench_memory` reports logically-occupied KV bytes; the
  hybrid arm additionally uses a non-allocating `CounterCache` so its bound is real.
