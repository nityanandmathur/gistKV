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

- **2026-07-11 — Seed-based reproducibility (EVALS/global rule #1) is not
  achievable: VoxCPM long-form generation is non-deterministic.** Same
  arm/seed/code gave `full` long_0000 = 336 s once and 416 s (runaway) another run
  (CUDA-kernel non-determinism through a chaotic AR loop). Consequence: long-form
  results are reported as **distributions over repeated seeds** (runaway rate + WER
  mean/std), not single reproducible numbers. This is also *why* H2 needs a
  controlled full-vs-hybrid comparison rather than one run each.

- **2026-07-11 — Position mode default = `absolute`, not `compact`.** task.md
  §positions.py suggested StreamingLLM-style compaction; measurement shows
  compaction causes a repetition death-spiral on long-form (WER 1.45 vs 0.49).
  Absolute-position windowing (retained keys keep true positions) is strictly
  better and is the shipped P1 config.

- **2026-07-11 — spksim (WavLM x-vector) needs a minimum segment length.** It
  crashes on very short audio ("kernel size 5 > input 3"); longcheck_eval guards it
  (→ NaN). The shared `spksim.py` should apply the same guard for the final grid.

- **2026-11-03 — P5 protocol added to EVALS.md (before any P5 run).** New, pre-registered:
  item-cluster bootstrap CIs, p90 WER, runaway rate (cap or WER > 0.5), failure classes,
  paired (item, seed) deltas, optional length guard, UTMOS (pinned), CMOS kit and the
  v2 "gist tames the tail" pass bands. Reason: the v1/v2 frontier tables used one long
  item and n=4–8 with run-to-run swings larger than the effects (e.g. W1024 0.519 vs
  0.675 in two runs), so claims need CIs on a multi-item set.

- **2026-11-03 — Server gist state is fp32.** The plain-PyTorch decode gist (GistState)
  accumulates S/z in the backbone dtype (bf16). The nanovllm gist pool accumulates in
  fp32 (4.7 MB/stream on VoxCPM2, vs ~2.4 MB in bf16). Applied to every server gist
  run; per-stream gist bytes are reported from the pool, not projected.
