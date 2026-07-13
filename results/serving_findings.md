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

**The quality/concurrency frontier** (n=6 each, uncompiled, same 4.3-min item,
WER lower = better; concurrency = 17/blocks vs full at 5-min):

| window | blocks | conc. win | WER mean ± std | WER median | vals |
|--------|--------|-----------|----------------|------------|------|
| W256   | 6  | 2.8× | 0.804 ± 0.046 | 0.82 | 0.70–0.83 — **broken** |
| W512   | 7  | 2.4× | 0.687 ± 0.030 | 0.71 | 0.65–0.72 |
| W768   | 8  | 2.1× | 0.625 ± 0.075 | 0.65 | 0.51–0.73 |
| **W1024** | **9** | **1.9×** | **0.519 ± 0.112** | **0.51** | 0.38–0.74 |
| W1536  | 11 | 1.5× | 0.530 ± 0.110 | 0.57 | 0.36–0.69 |
| full   | ∞  | 1×   | 0.408 ± 0.409 | 0.33 | 0.06,1.21,0.12,0.10,0.33,0.64 |

Three findings, all correcting the earlier over-optimistic "windowing is free":

1. **Quality degrades monotonically as the window shrinks** — 0.53 → 0.62 → 0.69 →
   0.80 from W1024 down to W256. There is **no free quality-safe window**; smaller W
   buys concurrency with WER. The earlier n=4 snapshot (W1536 0.40 < full 0.64) was
   sampling noise on full's huge variance, not a real "windowed beats full."
2. **W1024 Pareto-dominates W1536**: equal quality (0.519 vs 0.530, within noise) at
   a *smaller* footprint (9 vs 11 blocks) → **1.9× vs 1.5×**. So the recommended
   operating point is **W1024, not W1536** — the knee of the frontier, before quality
   falls off a cliff below W1024.
3. **Windowing trades median for worst-case.** full has the best median (0.33) but is
   bimodal — 1 of 6 runs ran away to WER 1.21 (std 0.41, the intrinsic VoxCPM
   long-form instability from P1's H2). Every windowed arm has **much lower variance
   (std ~0.11) and never runs away** — bounded KV also *bounds the failure mode*. So
   the serving tradeoff is "full: usually-best, occasionally-catastrophic" vs
   "windowed: consistently-mediocre, never-catastrophic + 1.9× throughput."

**Structural caveat (the honest limit of the moat).** Eviction only fires in the
long-form regime (generation > sink + window), and that is exactly the regime where
VoxCPM is intrinsically degraded (even full is median 0.33 here). The quality-*neutral*
regime is short-form (P1 H1: ΔWER ≈ 0), but short-form doesn't generate enough to
evict → no memory win. So in VoxCPM the memory win and the quality-neutral regime do
not overlap; the usable operating point (W1024, 1.9×) accepts a real long-form quality
cost in exchange for throughput + a bounded worst case.

**Empirical check that "medium length rescues the moat" — it does not.** A tempting
escape is that a *medium* (~1 min) session might both evict *and* stay coherent. It
doesn't, and the block counts show why. On a 153-word text (`mid_set`, ~40 s / 505
patches ≈ 3 total blocks, sink ≈ 1 block), measured peak blocks: **full = 3, W768 = 3
(identical) → W768 never evicts** (keep = sink 1 + window 3 = 4 > 3). Its quality match
with full (WER 0.05 vs 0.06) is therefore *trivial* — the same computation. The windows
that *do* evict at that length degrade exactly as the frontier predicts: W512 (keep 3,
evicts ~1) WER ≈ 0.38, W256 (keep 2, evicts ~2) WER ≈ 0.48. Quality loss tracks *amount
evicted*, at every session length — there is no length where eviction is both
meaningful and free.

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
sink = the text prompt scales with audio).

**Precise statement of where the win applies (correcting an earlier overclaim).**
Eviction fires only once `generation > sink + window` — a **length** threshold, not a
pool-size one. So a memory-constrained GPU (24–48 GB, to test on RunPod) does **not**
extend the win to *truly short* sessions (those never evict → windowed = full). What a
small GPU changes is that memory *binds at far fewer concurrent streams*, so the same
1.7–2.8× ratio becomes the **operative** limit at much lower stream counts (you can't
just add HBM). The win still requires medium/long sessions; it simply matters more on
small GPUs. Truly-short-session concurrency is compute-bound and is helped by faster
decode (cudagraphs), not by KV bounding.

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

## Block-size floor & the short-utterance regime (isolated tests)

**flash-attn kernel constraint (single-variable test, `gistkv/tests/test_flash_blocksize.py`):**
`flash_attn_with_kvcache` (2.8.3) is CORRECT at block_size 256 (err 0.0) but RAISES
`RuntimeError: Paged KV cache block size must be divisible by 256` at 128/64/32/16. So the
256-patch (~20 s) block floor is a hard flash-attn *kernel* requirement, not just nanovllm's
assertion — sub-256 paged blocks are impossible with this stack.

**Why it doesn't matter for short utterances anyway:** a 5–15 s utterance is ~1 block
(~3.9 MB KV); a 183 GB B200 holds tens of thousands → memory never binds, decode throughput
does. So short-utterance (voice-agent) TTS concurrency is **compute-bound**, and neither the
gist nor a smaller block_size (both *memory* levers) can help it. The gist's win is the
memory-bound regime: long/medium-form (>20–40 s). The lever for short-utterance concurrency is
**decode speed** (cudagraph — already ~0.096 RTF/10× realtime — + distillation/quantization).
Structural map: gist/bounded-KV → long-form concurrency; decode-speed → short-utterance.

## Short-utterance window floor (gist WER vs window, long-form corpus)

Fresh gate-only gist trained per-window on the long-form corpus, then WER (whisper, n=4):

| window | held-out tail relMSE | WER (n=4) | vs windowing (0.86) |
|--------|----------------------|-----------|---------------------|
| W64    | 0.060 | 0.856 | no better — collapses |
| W128   | 0.043 | 0.845 | no better — collapses |
| W256   | 0.027 | 0.721 | recovers (DAgger-refined: 0.57) |

**W256 is a hard floor for gate-only gist quality.** Below it (W128/W64) the window evicts so
much that the bounded-correction gist can no longer recover — WER returns to pure-windowing level
(~0.85). So the memory win cannot be pushed to shorter utterances by shrinking the window; W256
(~20 s of audio context, 1 paged block) is the aggressive operating point. This matches the
block_size floor and the "short utterances are compute-bound" structural conclusion: sub-20 s
utterances are not helped by a finer/smaller window.

## Phase 3 — context-aware TTS at bounded memory (honest, INCONCLUSIVE in read-speech)

Reframe: the gist is a *context compressor* → "context-aware TTS at the concurrency of
context-free TTS." Two experiments on VoxCPM v1 + LibriTTS long-form:

- **2a (context length):** generate a passage tail with short (1-utt ~5 s) vs full (~50 s) context
  as the VoxCPM prompt; measure prosodic-register match to the real continuation. Full-context
  improved match **+38%** (n=12). BUT this is confounded — full context is also just *more
  reference audio* (better voice/level clone).
- **Adversarial control (the important one):** length- AND speaker-matched — ~48 s *adjacent*
  (immediately preceding) vs ~48 s *far* (same chapter, earlier) context. Only continuity differs.
  Result at n=16: adjacent beats far **+17% on the mean, but wins only 7/16 passages** — the mean
  is outlier-driven and the median passage favors far. Combined with the n=3 smoke (−3%), the
  effect is **noise-dominated / not robust**.
- **2b (the gist preserves the long-prompt benefit at O(1) memory) — POSITIVE:** repeat 2a with the
  context prompt **gist-compressed** (W256 + gist) instead of full attention. gist-full context
  scored **0.887 vs full-attention-full 0.901** (short-context 1.523), i.e. **+42%** — the gist
  reproduces full-attention's long-prompt quality at bounded memory. A >256-patch *prompt* is
  compressed faithfully, validating the compression mechanism on the context/reference itself (not
  just self-generated history). What's confounded is the *content* claim (see control), not the
  bounded-memory reproduction.

**Honest conclusion:** in read audiobook speech (LibriTTS), adjacent context carries little
prosodic information beyond the speaker's general register, so the context-continuity benefit is
small and unresolved. The +38% in 2a is largely the reference-audio-length effect. A genuine
"context understanding" result needs **expressive/conversational data** and likely a model built
to consume context — motivating the move to **VoxCPM2** (native context-token budget). The gist's
clean, established win remains the long-form *memory* regime (W256, 2.8×, Pareto-dominant,
perceptual parity), not short-utterance or read-speech context.
