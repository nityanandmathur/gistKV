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

- **2026-07-11 — Long-set items are ~6 min, not exactly 5 min.** Pilot long texts
  are 900–943 words → ~6.0–6.3 min at 150 wpm. Applied identically to all arms;
  drift is measured over whatever length is generated. (EVALS.md said ~5 min.)

- **2026-07-11 — SIG-MOS proxy = torchaudio SQUIM_SUBJECTIVE.** EVALS names a
  "pinned DNSMOS/SIGMOS"; no aligned DNSMOS available, so a pinned MOS-predictor
  proxy is used (EVALS explicitly permits a proxy). Each segment scored with itself
  as its non-matching reference (SQUIM API takes no external ref).

- **2026-07-11 — Speaking rate is a voiced-onset-rate proxy.** EVALS wants
  syllables/s from forced alignment; no aligner installed, so a documented proxy
  (contiguous voiced runs per second) is used. Labeled a proxy in prosody.py.

- **2026-07-11 — Per-segment WER is a duration-proportional slice.** No forced
  aligner, so per-30s WER splits the normalized reference words proportionally to
  chunk duration. `wer_pooled` (concat hyps vs full ref) is the exact headline
  number; per-segment WER only surfaces catastrophic chunk failures.

- **2026-07-11 — H1/H2 read within the hybrid arms; 'full' is the noise-floored
  reference.** The hybrid cache path is provably equal to full attention in fp32
  (max err 6.7e-6) but bf16 + a long AR loop makes stock-`full` and hybrid-`W=∞`
  differ by a small waveform-level noise floor (~0.01 spksim). So the eviction
  effect is read across hybrid W values, and full-vs-largest-W estimates the floor.
