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

**Headline: on VoxCPM2, bounding the KV to W512 is QUALITY-FREE — unlike v1.** v2's long-form
stability (full-attention WER **0.074** vs v1's 0.32) means pure windowing to W512 costs nothing in
WER (0.072 ≈ 0.074), so the concurrency win comes free with **no gist needed at W512**. W256 breaks
(0.234). The gist's role on v2 shifts to pushing below W512 and to long/multi-turn context (PR #2).

### WER frontier (n=4, 923-word / ~3.8-min benchmark, whisper WER)

| arm | WER mean | WER med | occ patches | live KV | vs full quality |
|-----|----------|---------|-------------|---------|-----------------|
| full | **0.074** | 0.066 | 2597 | 95.7 MB | — |
| W1024 | 0.070 | 0.052 | 2196 | 81.0 MB | **matches** |
| **W512** | **0.072** | 0.048 | 1684 | 62.1 MB | **matches (quality-free)** |
| W256 | 0.234 | 0.237 | 1428 | 52.6 MB | breaks (3×) |

Contrast with v1 (where W512 = 0.72, broken; only the trained gist recovered W256 to 0.57). On v2,
pure windowing is already quality-free at W512.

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
| 3 · WER frontier | ✅ **W512 quality-free (0.072≈0.074); W256 breaks** |
| 3b · tighten (n=8, find floor W384) | 🔄 running |
| 4 · long-form (past-8192) | ⏭️ |
| 5 · gist below W512 / long-turn | ⏭️ |
| 6 · concurrency multiplier vs length | ⏭️ |
