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

_In progress — this section is updated as each step's result lands. See commits on this branch._

| step | metric | full attn | bounded / gist | verdict |
|------|--------|-----------|----------------|---------|
| 1 · lossless port | max abs err (W≥len) | — | 2.9e-5 / 7.6e-6 | ✅ lossless |
| 2 · v2 generation wiring | — | — | _pending_ | |
| 3 · short/medium | WER, spk-sim, KV bytes | _pending_ | _pending_ | |
| 4 · long-form | past-8192, spk-sim drift | _pending_ | _pending_ | |
| 5 · gist quality | WER long/multi-turn | _pending_ | _pending_ | |
| 6 · concurrency | max streams / GPU | _pending_ | _pending_ | |
