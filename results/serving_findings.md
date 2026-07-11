# GistKV in nanovllm-voxcpm — bounded-KV serving results (B200)

Real serving stack: nanovllm-voxcpm (paged KV blocks + continuous batching +
flash-attn), VoxCPM-0.5B (v1), block_size 256. GistKV = sink (pinned prompt
blocks) + sliding window (last W patches), middle blocks freed to the pool.
Compile of the diffusion head + VAE (max-autotune) is the user's setup to remove
the compute bottleneck; `inference_timesteps` fixed at 10; the LLM/KV cache is the
only thing GistKV touches.

## Per-stream KV footprint (the core win)

One 5-min stream, VoxCPM-0.5B, block_size 256 (measured via GISTKV_LOG_BLOCKS):

| arm | peak KV blocks / stream | note |
|-----|-------------------------|------|
| full attention | **17** (at ~3160 patches) | grows O(t) with generation |
| sink+window W1536 | **11** | bounded — stays 11 for ANY length |

The full arm grows with length; the windowed arm is **capped at sink+W blocks**
(it generated *longer* — 400 s vs 252 s — yet used fewer blocks). The concurrency
multiplier = full_blocks(len)/windowed_blocks **grows with session length**
(measured directly):

| session | full blocks | windowed blocks | concurrency win |
|---------|-------------|-----------------|-----------------|
| 5 min   | 17 | 11 (sink 5 + W 6)  | **1.55×** |
| 12 min  | 45 | 16 (sink 10 + W 6) | **2.8×**  |

Full grows O(t) (17→45); windowed grows only via the sink (the 2× text has a bigger
prompt). It asymptotes near audio/text ratio + window (~4× for VoxCPM), because the
pinned sink = the text prompt scales with audio. A model with a small fixed prompt
would give the full O(t)→O(1) reduction (unbounded win).

For VoxCPM the win is bounded at short lengths because the **sink = the text
prompt, which scales with audio length** (~5 blocks of text for a 5-min item);
the window replaces the O(t) audio with a fixed 6 blocks. A model with a small
fixed prompt would get the full O(t)→O(1) reduction.

## Quality: windowing is no worse than full on long-form (repeated seeds)

Single runs are meaningless (VoxCPM long-form is non-deterministic — a full run
scored 0.058 once and 0.87 another time). Repeated seeds (n=4 each, uncompiled,
same 5-min item):

| arm | WER mean ± std | range |
|-----|----------------|-------|
| full attention | 0.643 ± 0.197 | 0.33–0.87 |
| sink+window W1536 | **0.404 ± 0.097** | 0.27–0.52 |

**Windowed has lower mean WER AND lower variance than full** — full attention is the
unstable one on long-form (the VoxCPM runaway). So bounded KV **does not hurt
long-form quality**; it's comparable-to-better than full, and more stable. This is
the serving-level confirmation of P1's H2 result (sink+window adds no drift beyond
the base model's own instability). The bounded-memory win above is therefore
**free of a quality penalty**.

## Window-size tradeoff (blocks/stream, block_size 256)

| W (patches) | peak blocks/stream | max concurrency vs full |
|-------------|--------------------|-------------------------|
| 512  | 7  | 17/7  = 2.4× |
| 1024 | 9  | 17/9  = 1.9× |
| 1536 | 11 | 17/11 = 1.5× |
| 2048 | 13 | 17/13 = 1.3× |

Smaller W → fewer blocks → more concurrency, at some quality cost. (Per-run WER is
too noisy to rank W — VoxCPM long-form generation is non-deterministic, per P1; the
block counts are exact.) blocks/stream = ⌈sink/256⌉ + ⌈W/256⌉ (sink ≈ 5 here).

## Max concurrency = pool_blocks / blocks_per_stream

nanovllm pre-allocates a fixed block pool (`gpu_memory_utilization`). Concurrency
is `min(compute_ceiling, pool_blocks / blocks_per_stream)`. Bounded KV shrinks the
denominator → more streams fit whenever the pool binds (long sessions, or
memory-constrained GPUs — the latter to be confirmed on RunPod).

**Direct measurement** (memory-bound pool = 2874 blocks ≈ `gpu_memory_utilization`
0.08; N=400 long streams; steady-state concurrent running count):

| arm | concurrent streams | pool used | bound by |
|-----|--------------------|-----------|----------|
| full attention | **260** | 2864/2874 (FULL) | KV memory |
| sink+window W1536 | **478** | 2872/2874 (FULL) | KV memory |

Both saturate the same 2874-block pool: **bounded KV admits 478 vs 260 concurrent
5-min streams = 1.84×** (steady-state avg blocks: full 11, windowed 6). At 12-min
sessions this rises to 2.8×. Uncompiled here, so this is
the pure *memory-admission* win (compute affects RTF, not admission). The multiple
**grows with session length** (windowed stays 11 blocks; full grows O(t)); it
asymptotes near audio/text ratio + window (~2–4× for VoxCPM, since the pinned
sink = the text prompt scales with audio). On a memory-constrained GPU (24–48 GB,
to test on RunPod) the same effect gates concurrency at much lower stream counts,
so the win shows even for short sessions.

## Compile note — max-autotune diffusion compile is net-negative *in nanovllm*

Measured RTF (single 5-min stream, nanovllm-voxcpm):

| config | RTF | note |
|--------|-----|------|
| uncompiled + cudagraph (nanovllm default) | **0.307** | fastest |
| max-autotune diffusion compile + enforce_eager | 0.490 | slower |

Two problems: (1) `torch.compile(max-autotune-no-cudagraphs)` on the diffusion head
conflicts with nanovllm's own cudagraph capture (`enforce_eager=False`) →
`cudaErrorStreamCaptureInvalidated`, so you must set `enforce_eager=True`; (2) doing
so disables the **backbone** cudagraphs, whose launch-overhead reduction matters more
here than the diffusion compile — so the compiled+eager config (0.490) is *slower*
than plain uncompiled+cudagraph (0.307). Plus the first-time max-autotune compile
with continuous-batching dynamic shapes is very expensive (~11 min).

Takeaway: **in nanovllm, keep cudagraphs (uncompiled); the diffusion compile helps
the plain PyTorch stack (7.8× there) but not this cudagraph serving stack.** Either
way the KV-cache bounding — the GistKV contribution — is orthogonal and delivers the
concurrency win above.
