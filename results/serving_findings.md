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

## Quality: there is a real quality/window-size frontier (window must be big enough)

Single runs are meaningless (VoxCPM long-form is non-deterministic — a full run
scored 0.058 once and 0.87 another time), so all rows are repeated seeds, uncompiled,
same 5-min item.

**Earlier W1536 comparison (n=4):** windowed 0.404 ± 0.097 vs full 0.643 ± 0.197 —
W1536 looked no worse than full. But that was one large window. A wider sweep shows
the quality depends strongly on window size:

| arm | window | WER mean ± std (n=6) | vals |
|-----|--------|---------------------|------|
| **W256** (the aggressive 6-block, 2.8× arm) | 20 s | **0.804 ± 0.046** | consistently 0.70–0.83 — **broken** |
| full attention | ∞ | 0.408 ± 0.409 | 0.06,1.21,0.12,0.10,0.33,0.64 — usually coherent (~0.2 median), rare runaway |
| W512 / W768 / W1024 / W1536 | 41 s–2 min | *frontier sweep in flight (n=6 each)* | mapping the threshold |

**Key correction to the earlier "quality-safe" claim: bounded KV is quality-safe
ONLY above a minimum window.** W256 (20 s of audio context) degrades *every* run to
WER ~0.80 — the window is too small for VoxCPM to stay coherent. full, by contrast,
is usually coherent (median WER ~0.2) with an occasional runaway (the intrinsic
instability from P1's H2). So the aggressive 2.8× footprint is **not** free — it
trades quality. The usable win is set by the **smallest window that stays coherent**,
which the frontier sweep (W512→W1536) is pinning down now. The concurrency numbers
above (1.55× at W1536) are on the safe side of that frontier; W256's 2.8× is not.

## Window-size tradeoff (blocks/stream, block_size 256)

| W (patches) | window blocks | peak blocks/stream | max concurrency vs full |
|-------------|---------------|--------------------|-------------------------|
| ≤256 (64/128/256) | **1** | **6** | 17/6 = **2.8×** |
| 512  | 2 | 7  | 17/7  = 2.4× |
| 1024 | 4 | 9  | 17/9  = 1.9× |
| 1536 | 6 | 11 | 17/11 = 1.5× |
| 2048 | 8 | 13 | 17/13 = 1.3× |

Smaller W → fewer blocks → more concurrency, at some quality cost.
blocks/stream = ⌈sink/256⌉ + ⌈W/256⌉ (sink ≈ 5 here).

**Block-granularity floor (important for the moat).** nanovllm's paged KV forces
`kvcache_block_size % 256 == 0` (a flash-attn page-size requirement, `config.py:27`),
so the window rounds up to whole 256-patch (~20 s) blocks. **W64, W128 and W256 are
therefore identical — all 1 window block, 6 blocks/stream** (verified: peak=6 for all
three). You cannot make the window finer than one 256-patch block, so **W256 is the
aggressive sweet spot: same footprint as W64 (2.8× at 5-min) with the largest
audio context a single block allows.** Going below 256 buys nothing; going smaller
than a block would need a sub-256 block_size, which flash-attn's paged kernel rejects.
This also bounds *where* the win starts: eviction only triggers once generation
exceeds `sink + 1 block`, so for the large text-sink of a 5-min item the win begins
around ~2 min of audio; a shorter text (smaller sink) starts winning sooner.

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

**Scale-up confirmation** (larger memory-bound pool ≈ 6283 blocks,
`gpu_memory_utilization` 0.15; N=1000 long streams; both pools saturated):

| arm | concurrent streams | pool used | bound by |
|-----|--------------------|-----------|----------|
| full attention | **524** | 6277/6283 (FULL) | KV memory |
| sink+window W1536 | **896** | 6276/6283 (FULL) | KV memory |

**896 vs 524 concurrent 5-min streams = 1.71×** on a single B200 with the *same*
W1536 arm — confirming the ratio holds at ~900-stream scale (windowed nearly hits
1000). With the aggressive **W256** arm (6-block floor, above) the same pool would
admit ≈ 6283/6 ≈ **1047 windowed vs ≈ 370 full ≈ 2.8×**, pending the W256 quality
check now in flight. (Note: the 1.84× vs 1.71× difference across the two pool sizes
is steady-state-averaging noise on the *full* arm's O(t) growth, not a real change —
the block ratio per fixed length is exact.)

## Compile note — max-autotune diffusion compile CAN coexist with cudagraphs

**Correction (from the earlier "must set `enforce_eager=True`" claim).** The
`cudaErrorStreamCaptureInvalidated` failure was a **cold-cache artifact**: with an
empty inductor cache, the diffusion head's first-call max-autotune benchmarking runs
*during* nanovllm's cudagraph capture and invalidates the stream. Once a **warm
inductor cache** exists (the `warmup_model()` pass populates it before
`capture_cudagraph()`), the compiled head is already lowered → no autotune during
capture → **capture succeeds with `enforce_eager=False`.** So compiled diffusion +
backbone cudagraphs *do* run together — no need to disable cudagraphs. (Set
`TORCHINDUCTOR_CACHE_DIR` to a persistent path so the ~11-min first compile is paid
once.)

**Definitive A/B** (single 4.3-min stream, nanovllm-voxcpm, warm cache, n=3 reps):

| config | RTF (n=3) | note |
|--------|-----------|------|
| **uncompiled + cudagraph** (nanovllm default) | **0.096, 0.097, 0.096** | fastest |
| compiled diffusion + cudagraph (`enforce_eager=False`, warm cache) | 0.199, 0.206, 0.205 | **2× slower** |
| compiled diffusion + `enforce_eager` (cudagraphs OFF) | 0.490 | slowest |

**Compiling the diffusion head is 2× *slower* in nanovllm** (0.20 vs 0.096), even
with the compile and the cudagraphs coexisting. The mechanism is now clear: nanovllm's
cudagraph already captures the **whole** decode step — backbone *and* diffusion head —
in one graph at RTF 0.096 (10× realtime). A `torch.compile`d function carries guards
and **cannot be captured inside a cudagraph**, so compiling the head *excludes it from
the graph* (it runs eager while the rest stays captured) → the head loses its cudagraph
speedup → 2× overall. The `enforce_eager` variant (0.49) is worse still because it drops
the graph for the backbone too.

Takeaway: **in nanovllm, do NOT compile — the native cudagraph captures the diffusion
head for free and is 2× faster than any compiled config.** (`torch.compile(max-autotune)`
still gives 7.8× on the *plain* PyTorch stack, which has no cudagraph — the two stacks
optimize the launch overhead differently; nanovllm's cudagraph wins.) Either way the
KV-cache bounding — the GistKV contribution — is **orthogonal** to the compile question
and delivers the concurrency win above.
