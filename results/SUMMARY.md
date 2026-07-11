# GistKV — project summary (read me first)

Bounded-memory streaming TTS on VoxCPM-0.5B. Full details in the per-phase docs
(`docs/*.html`, GitHub-Pages-ready) and `results/*.md`. Everything is committed and
pushed to `main`; large artifacts are on the private HF dataset
`nityanandmathur/gistkv-artifacts`. Vendored VoxCPM + nanovllm-voxcpm (with GistKV
changes) are in `vendor/` for reproduction.

## The arc

**P0 — audit** (`results/p0_audit.md`, `docs/p0_audit.html`). VoxCPM = two MiniCPM
backbones (base_lm 24L + residual_lm 6L) + a per-patch diffusion head. The head
reads only the *current* backbone hidden + previous patch, **zero KV history**
(verified by a 20-step conditioning trace) → **the surgery is backbone-only**. RoPE
(absolute), 16 kHz, 80 ms/patch, 15 360 B/patch KV.

**P1 — sink+window (training-free)** (`results/p1_findings.md`, `docs/p1_results.html`).
Three-region cache (pinned sink + sliding window + StreamingLLM RoPE re-index),
**verified exactly equal to full attention when W≥len (max err 6.7e-6)**.
- H1 (short-form ≤30 s): **neutral** (ΔWER 0.0; the −0.006 spksim is a bf16 floor).
- Position geometry: **absolute >> compact** (compact collapses into a repetition
  death-spiral, WER 1.45 vs 0.49).
- **H2 (long-form drift): FALSIFIED.** Controlled repeats: full attention runs away
  50% (4/8), sink+window 33% (4/12) — the long-form failure is an **intrinsic
  VoxCPM instability** (non-deterministic; even full attention runs away), *not* the
  cache. sink+window is no worse. So the gist (P2) would fix a non-problem → **P2
  not built** (per the pre-registered gate).

**Compile** (`results/concurrency_analysis.md`). `torch.compile(max-autotune)` on the
diffusion head + VAE = **7.8× decode** on the plain PyTorch stack (RTF 0.83→0.106),
proving VoxCPM is **not compute-bound** — so the concurrency ceiling is KV memory.

**P3 — high-concurrency serving** (`results/serving_findings.md`, `docs/serving.html`).
GistKV sink+window **KV eviction implemented in nanovllm-voxcpm** (real paged-KV +
continuous-batching + flash-attn stack; 5-edit patch, recon-validated).
- **Per-stream KV bounded**: full 17 blocks (5-min) / 45 (12-min) grows O(t);
  windowed stays 11 / 16 (only the text sink grows).
- **Concurrency (measured, same 2874-block pool): full 260 → windowed 478 = 1.84×
  at 5-min, 2.8× at 12-min**, growing with length (asymptote ~4× for VoxCPM, bounded
  because the pinned sink = the text prompt scales with audio).
- **Quality-safe (repeated seeds, n=4)**: windowed WER 0.40±0.10 vs full 0.64±0.20 —
  windowing is *lower* mean + variance (full is the unstable one on long-form). No
  quality penalty for the concurrency win.
- Compile is **net-negative in nanovllm** (conflicts with its cudagraphs; eager+compile
  0.490 vs uncompiled+cudagraph 0.307) — keep cudagraphs; KV bounding is orthogonal.

## Headline

Bounded, **quality-safe** KV (H1 neutral, H2: no added drift) multiplies concurrent
long-form TTS streams **1.8–2.8×** on one B200 (growing with session length), in a
production serving stack. Positive systems result; the P1 study is the safety
argument.

## Open / next (for RunPod smaller GPUs)

On a 183 GB B200 the block pool rarely binds for short sessions (compute binds first),
so the memory win shows for long sessions / constrained memory. **On a 24–48 GB GPU
the pool binds far sooner → the 1.8–2.8× (and higher) should apply even to short
sessions.** That's the clean next measurement once the RunPod key is available.

Caveats: windowed long-form quality vs full needs repeated-run distributions (VoxCPM
is non-deterministic — single-run WER is noisy); preemption + windowed re-prefill is
an unhandled edge case (rare with bounded KV); the ~2–4× ceiling is VoxCPM-specific
(text-heavy sink).

## Reproduce

`bash scripts/setup_vendor.sh` (needs flash-attn built from source on Blackwell);
`python gistkv/scripts/convert_ckpt_safetensors.py` (v1 checkpoint for nanovllm);
`GISTKV_WINDOW=1536 python gistkv/scripts/nano_window_test.py` (windowed generation);
`gistkv/scripts/nano_concurrency.py` (the concurrency sweeps). Unit tests:
`python gistkv/tests/test_cache_equivalence.py` + `test_hybrid_model_equivalence.py`.
