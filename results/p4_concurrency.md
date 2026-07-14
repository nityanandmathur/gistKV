# P4 · VoxCPM2 bounded KV + gist — maximise concurrency at WER/quality parity

**Task (#11).** Port the GistKV bounded-cache + gist to VoxCPM2 (SOTA, 4.8× fatter per-stream KV)
and measure the concurrency win across short / medium / long form, holding WER and speaker-similarity
at parity with full attention.

**Why v2 is the better vehicle** (`results/voxcpm2_findings.md`): the v2 diffusion head still reads
no backbone KV (surgery stays backbone-only); per-stream KV is 302 MB (4.8× v1's 63 MB), so bounding
it saves more; and v2's *native* long context makes per-stream concurrency worse, so the gist is
still needed.

## Plan → verify

1. **Port the bounded cache to v2** → verify: lossless when W≥len, both backbones. ✅ **DONE**
   (`test_v2_hybrid_equivalence.py`: base_lm err 2.9e-5, residual_lm no-RoPE 7.6e-6, cos 1.0).
2. **Wire the bounded cache into v2 generation** → verify: generates audio; W≥len matches full.
3. **Short/medium (≤90 s)**: bounded buffer right-size → verify WER≈full, spk-sim≥0.99, buffer ~16× smaller.
4. **Long (multi-min)**: generate past the 8192 wall with bounded KV → verify no crash, drift bounded.
5. **Gist compression** for long/multi-turn quality (training-free pooling first; distill only if needed).
6. **Concurrency**: max streams bounded vs full on one GPU.

## Outcome

**Headline (honest, n=8): on VoxCPM2, W512 matches full's MEDIAN WER but bounding adds a fatter tail
— and v2 is far more long-form-stable than v1.** Full-attention median WER **0.057** (v1 was 0.32).
W512 median **0.061** (matches full) but mean 0.106 — 2/8 runs degrade; the tail worsens as W shrinks
(W384 2/8 runaway, W256 broken at median 0.326). So bounding to W512 is *usually* equal to full but
adds occasional degradation → **the gist has a clear role on v2: tame the W512/W384 tail and push
below.** (An earlier n=4 read suggested "quality-free at W512"; the n=8 tail correction is the honest one.)

### WER frontier (n=8, 923-word / ~3.8-min benchmark, whisper WER)

| arm | WER mean | WER **med** | std | reading |
|-----|----------|-------------|-----|---------|
| full | 0.058 | **0.057** | 0.038 | 1/8 elevated (intrinsic VoxCPM instability) |
| W512 | 0.106 | **0.061** | 0.111 | median matches full; 2/8 elevated (tail) |
| W384 | 0.174 | **0.060** | 0.215 | median matches; 2/8 runaway |
| W256 | 0.309 | 0.326 | 0.185 | broken |

Contrast with v1 (W512 = 0.72, fully broken; the trained gist recovered W256 to 0.57). On v2 the
*median* is already good at W512; the open problem is the **tail**, which the gist should reduce.

### Memory / concurrency
At this 923-word benchmark the win is modest (W512 62 MB vs full 96 MB = **1.54×**) because the
**text sink (~1172 patches) dominates** — the audio is only ~1425 patches. Full is O(t); bounded caps
at sink+W, so the multiplier **grows with audio length** and is far larger for typical shorter prompts.
Full also preallocates 302 MB (8192 slots) vs bounded's sink+W — the real paged-server lever.

**Concurrency multiplier (paged KV, W512, full O(t) vs bounded sink+W), by session length:**

| audio | long-text sink (~1172p) | short prompt sink (~65p) |
|-------|-------------------------|--------------------------|
| 1 min | 1.00× | 1.00× (audio < window, no evict) |
| 3.8 min | 1.54× | 2.58× |
| 6 min | 2.03× | 4.01× |
| 12 min | 3.37× | 7.91× |
| ~22 min (8192 cap) | 4.86× | **14.2×** |

The multiplier grows with audio length and is far larger for typical (short-prompt) TTS. Full caps at
8192 (302 MB); bounded caps at sink+W permanently — so at the 8192 wall full simply cannot continue
while bounded runs indefinitely (the long-form capability win, PR #2 territory).

| step | status |
|------|--------|
| 1 · lossless port | ✅ 2.9e-5 / 7.6e-6 |
| 2 · v2 generation wiring | ✅ generates valid audio |
| 3 · WER frontier (n=8) | ✅ **W512 matches full MEDIAN (0.061 vs 0.057), fatter tail; W256 breaks** |
| 4 · concurrency multiplier vs length | ✅ 2.6×→14× (short prompt), grows with length |
| 5 · short-utterance (10–20 s) | ✅ **compute-bound ~128–256 streams; decode speed is the lever, not memory** |
| 6 · gist to tame the W512 tail / long-multi-turn | ⏭️ (→ also PR #2) |
| 7 · long-form past-8192 wall | ⏭️ |

## Short-utterance (10–20 s) concurrency — the honest answer

A 15 s v2 utterance is **94 patches**. Static-batch sweep (right-sized cache, uncompiled):

| B | wall | RTF | throughput | peak mem |
|---|------|-----|-----------|----------|
| 1–128 | **~7.8 s (flat)** | ~0.5 | 0.1 → **17 streams/s** | 5–7 GB |
| 192 | 9.5 s | 0.63 | 20 | 8 GB |
| 256 | 11.7 s | 0.78 | 22 | 9 GB |

- **Batching short streams is nearly free up to ~128**, then decode saturates. **Memory never binds**
  (9 GB at B=256; right-sized allows ~17,600, stock allows 546).
- **⇒ Short-utterance concurrency is COMPUTE-bound at ~128–256 streams**, well below any memory cap. So
  the **gist / right-sizing / smaller blocks do NOT boost it** — the lever is **decode speed**
  (cudagraph, fewer diffusion timesteps, distillation, quantization).
- **Nuance by GPU size:** on a big B200 (170 GB) compute (≈128) binds before memory (546), so right-sizing
  doesn't help. On a **memory-constrained GPU** (e.g. 24 GB: stock 302 MB caps at ~63 streams < compute
  128), **right-sizing the 302 MB over-allocation → 9.4 MB does help** (up to ~2×, until compute binds).
**cudagraph decode IS the boost.** Compiling the v2 diffusion head (`tts.optimize()`) gives ~8× faster
per-stream decode:

| B | uncompiled wall | cudagraph wall | cudagraph RTF | throughput |
|---|-----------------|----------------|---------------|-----------|
| 1 | 7.79 s | **0.95 s** | 0.063 | 1.1 |
| 16 | 7.88 s | 1.35 s | 0.090 | 11.9 |
| 64 | 7.88 s | 2.64 s | 0.175 | 24.3 |
| 128 | 7.55 s | 4.53 s | 0.301 | 28.2 |
| 256 | 11.7 s | 9.00 s | 0.598 | 28.4 |

- Per-stream RTF 0.52 → **0.063** (8× faster than realtime at B=1). **Usable concurrency at RTF ≤ 0.3
  rises from 0 → ~128 streams**; throughput ~28 streams/s; memory still 12 GB at B=256.
- **⇒ The short-utterance concurrency boost is decode speed, not memory.** cudagraph alone = 8×; further
  headroom from fewer diffusion timesteps + distillation + quantization. (Caveat: cudagraph helps a
  static-batch / plain stack; inside nanovllm — which has its own cudagraph — compiling is net-negative,
  per P3, so the win applies where the diffusion head isn't already graph-captured.)
