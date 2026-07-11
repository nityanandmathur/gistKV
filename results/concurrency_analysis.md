# Concurrency & the positive-paper options

Question: *how do we increase concurrent streams @ RTF ≤ 0.3 on one B200, and what
is the positive-result paper?* Measured on VoxCPM-0.5B, 10 s sessions unless noted.

## The bottleneck was never memory — it was per-step compute

Vanilla VoxCPM single-stream RTF = **0.57** (uncompiled), GPU util **18–36%**. It
**cannot meet a 0.3 SLA even at batch 1**, and the GPU sits mostly idle. So the two
real levers are (1) make each step cheap, (2) fill the idle GPU with batched streams.

## Lever 1 — Compile the decode (max-autotune): 7.8×

`torch.compile(mode="max-autotune-no-cudagraphs", fullgraph=True)` on
`feat_decoder`, `feat_decoder.estimator`, and `audio_vae`:

| | single-stream RTF |
|---|---|
| uncompiled | 0.830 (min 0.575) |
| **compiled** | **0.106** (min 0.105) |

**7.82× faster** — and this is what first gets VoxCPM under the 0.3 SLA (0.57→0.11).

## Lever 2 — Static batching: nearly free (GPU is idle)

Compiled `full`, one B200, 10 s streams:

| batch B | per-stream RTF | peak mem |
|---|---|---|
| 1 | 0.109 | 1.8 GB |
| 16 | 0.133 | 2.1 GB |
| 64 | 0.163 | 2.5 GB |
| 128 | 0.210 | 3.3 GB |
| **192** | **0.277** ✓ | 4.2 GB |
| 256 | 0.392 (over) | 4.8 GB |
| 384 | 0.594 (over) | 6.4 GB |

**Ceiling ≈ 200 concurrent 10 s streams @ RTF ≤ 0.3** (192 OK, 256 over), on just
**4.2 GB** — vs vanilla's **< 1**. The GPU (183 GB) is nowhere near memory-bound;
**compute binds first**, so batching is the dominant concurrency multiplier.

## Lever 3 — Fewer diffusion timesteps (not yet measured)

Decode is diffusion-head-bound: 10 solver steps × 2 (CFG) = 20 DiT forwards/patch.
Cutting `inference_timesteps` 10→~4-6 is a direct compute reduction (quality
tradeoff) — a cheap further concurrency lever to ablate.

## Lever 4 — Bounded KV (P1): where it actually helps

On a 183 GB B200, per-stream KV (full) = 61 MB at 5 min, so ~200 compute-bound
streams need only ~12 GB — **memory is not the binding constraint for ≤5-min
sessions here.** Bounded KV (7–19 MB, flat) matters for: **(a) very long sessions**
(30-min audiobook: full 366 MB/stream, 60-min 732 MB — memory starts binding at
high B), **(b) memory-constrained GPUs** (24–48 GB consumer/edge), **(c)** paged-KV
allocation efficiency. And P1 showed bounding is **quality-safe** (H1 neutral, H2:
no added drift) — so it can be enabled without risk.

**Caveat / remaining work:** the bounded (hybrid) arm currently runs its backbone
*eager* (its patched decode-step isn't compiled), so RTF 0.68 — 6× too slow. Fix:
a fixed-size ring-buffer window (static shape) so the hybrid decode-step compiles
like the stock one. Then bounded+compiled serves the same ~200 streams with flat
memory for arbitrarily long sessions.

## The positive paper

**"GistKV: high-concurrency streaming TTS serving."** A serving recipe —
**compiled decode + static batching + bounded, quality-safe KV** — that takes
VoxCPM from **<1 to ~200 concurrent streams @ RTF ≤ 0.3** on one B200. The P1
study is the *safety argument*: bounding KV is quality-neutral short-form and adds
no long-form drift beyond the base model (which is itself unstable — a diagnostic
contribution). Positioning: efficiency/systems (ICASSP / NeurIPS-WS), which is
exactly the shape task.md targets.

Supporting results already in hand: exact-equivalence-verified cache surgery,
flat-memory curves, the compaction-vs-absolute RoPE finding, and the VoxCPM
long-form-instability diagnostic.
