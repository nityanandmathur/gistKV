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
  cache. sink+window is no worse. The pre-registered gate said stop here — **but it
  was overridden**: eviction still costs WER on a smooth quality frontier (see P3), a
  well-posed target the gist (P2, below) then solved.

**Compile** (`results/concurrency_analysis.md`). `torch.compile(max-autotune)` on the
diffusion head + VAE = **7.8× decode** on the plain PyTorch stack (RTF 0.83→0.106),
proving VoxCPM is **not compute-bound** — so the concurrency ceiling is KV memory.

**P3 — high-concurrency serving** (`results/serving_findings.md`, `docs/serving.html`).
GistKV sink+window **KV eviction implemented in nanovllm-voxcpm** (real paged-KV +
continuous-batching + flash-attn stack; 5-edit patch, recon-validated).
- **Per-stream KV bounded**: full 17 blocks (5-min) / 45 (12-min) grows O(t);
  windowed stays 11 / 16 (only the text sink grows).
- **Concurrency (measured): full 260 → windowed(W1536) 478 = 1.84×** at 5-min on a
  2874-block pool; **full 524 → windowed 896 = 1.71×** on a larger 6283-block pool
  (windowed nears 1000 streams). Grows with session length (12-min → 2.8×).
- **Quality/concurrency frontier (n=6 each), NOT a free win** — WER degrades
  monotonically as the window shrinks: W1024 0.52, W768 0.63, W512 0.69, W256 0.80
  (broken); full median 0.33 but bimodal (1/6 ran away to 1.21). Two real findings:
  **W1024 Pareto-dominates W1536** (equal WER, 9 vs 11 blocks → 1.9× vs 1.5×, the
  recommended operating point), and **windowing bounds the worst case** (std ~0.11,
  never runs away) at a worse median. Structural limit: eviction only fires in the
  long-form regime where VoxCPM is intrinsically degraded; the quality-neutral regime
  (short-form, H1) doesn't evict — so in VoxCPM the memory win and the quality-neutral
  regime don't overlap.
- Compile is **net-negative in nanovllm** — definitive A/B (n=3, warm cache):
  uncompiled+cudagraph **0.096** vs compiled-diffusion+cudagraph **0.203** (2× slower).
  nanovllm's cudagraph already captures the diffusion head; a compiled fn can't be
  captured so it's forced out of the graph → runs eager. (`enforce_eager=False` DOES
  work with a warm inductor cache — it's just slower.) Keep cudagraphs, don't compile;
  KV bounding is orthogonal.

**P2 — the gist (training)** (`results/p2_findings.md`, `docs/p2_gist.html`). The frontier
proved the evicted KV holds *recoverable* information (grows with eviction depth, relMSE
0.01→0.14). A fixed-size query-readable gist `S = Σ γᵗ·kvᵀ` recovers it: teacher-forced gap
closure generalizes to held-out long-form (relMSE 0.0001) and the **O(1) decode is exact**
(equivalence 1e-4). Free-running failure was **over-reliance** (co-adaptation amplifies drift,
WER 0.99); fixed by a **bounded-correction** read (gate-only) + **DAgger** on the model's own
generations. **Headline (matched, gist pooled n=12): the gist Pareto-DOMINATES pure bounded-KV.**
At W256 (2.8× concurrency, +3% memory) the gist scores **WER 0.57**, matching-or-beating every
pure-windowing point (W256 0.86 / W512 0.72 / W768 0.63 / W1024 0.68) at the *highest* concurrency
— so **both more concurrency and better quality** than pure bounded KV (≈1.3× more concurrency at
equal quality). Best runs (0.33) reach full's median; not yet full's mean (0.57 vs 0.32) — and
**parity is characterized as an architecture problem, not a training one**: compression is
sufficient (linear / multi-γ / faithful-landmark gists all tie ~79% teacher-forced) but the
adaptive *read* is the untamable bottleneck — every robustifier (noise-aug, scheduled sampling,
DAgger round-2, differentiable K-step rollout) and a **scaled full fine-tune on 45 hr** (free-run
WER stayed ~0.81) fails to close it. It dominates the deployable bounded-KV regime. Checkpoints on
private HF `nityanandmathur/gistkv-checkpoints`.

## Headline

Bounded KV multiplies concurrent long-form TTS streams **1.7–2.8×** on one B200
(measured up to 896 concurrent streams, growing with session length) in a production
serving stack, **at a quality cost that is a smooth frontier, not free**: the
recommended **W1024** operating point (1.9×) holds median WER ≈ 0.52 and — unlike
full attention — never runs away, trading full's better-but-bimodal median (0.33,
1/6 catastrophic) for consistent, bounded behavior + throughput. The honest limit:
eviction only fires in the long-form regime, which is exactly where VoxCPM is
intrinsically unstable, so the memory win and the quality-neutral short-form regime
(H1) do not overlap. A systems win with a clearly-drawn quality tradeoff — the P1
study (H2: no *added* drift) is the safety argument.

## Open / next (for RunPod smaller GPUs)

On a 183 GB B200 the block pool rarely binds for short sessions (compute binds first).
The memory win applies to **medium/long sessions that actually evict** (`gen > sink +
window`) — a length threshold, not a pool-size one. **On a 24–48 GB GPU the pool binds
at far fewer concurrent streams, so the same 1.7–2.8× becomes the operative limit at
much lower stream counts** (you can't just add HBM) — that's the clean RunPod
measurement. It does NOT extend the win to *truly short* sessions, which never evict
(those are compute-bound and helped by cudagraphs, not KV bounding). A further open
item: test the quality/window frontier at *medium* (1–2 min) lengths — the frontier
above is at 4.3 min (the intrinsically-degraded regime); the tradeoff may be gentler
at medium length, though eviction also fires less there.

## Short-utterance floor + newer directions

**Short-utterance floor.** The gist is a long-form *memory* lever: **W256 (~20 s, one
paged block) is a hard quality floor** — W128 (0.845) and W64 (0.856) collapse to
windowing-level — and **block_size 256 is a hard flash-attn kernel floor**. Sub-20 s
utterances are ~1 block and **compute-bound**, so neither the gist nor a smaller window
helps them.

**Context-aware (open).** Framed as a context *compressor*, the gist reproduces long-*prompt*
quality at O(1) memory (2b: +42%, gist-full 0.887 ≈ full-attn 0.901) — the compression
mechanism is validated on the prompt itself. But a length+speaker-matched control showed
adjacency is **noise-dominated** (+17% mean, 7/16 wins), so genuine content-continuity is
**unresolved in read audiobook speech** and needs expressive/conversational data.

**P4 · VoxCPM2 (in progress)** (`results/voxcpm2_findings.md`). The v2 diffusion head still
reads **no backbone KV**, so the gist ports backbone-only; per-stream KV is **302 MB (4.8× v1)**
and batches cleanly, so the payoff is larger. v2's native long context makes per-stream
concurrency *worse*, so the gist is still needed — short/medium is a **lossless buffer
right-size**, long/multi-turn is where the gist is **load-bearing**.

Caveats: long-form WER is noisy and high for *all* arms (VoxCPM long-form is
intrinsically unstable — even full is median 0.33 at 4.3 min); preemption + windowed
re-prefill is an unhandled edge case (rare with bounded KV); the ~2–4× ceiling is
VoxCPM-specific (text-heavy sink).

## Reproduce

`bash scripts/setup_vendor.sh` (needs flash-attn built from source on Blackwell);
`python gistkv/scripts/convert_ckpt_safetensors.py` (v1 checkpoint for nanovllm);
`GISTKV_WINDOW=1536 python gistkv/scripts/nano_window_test.py` (windowed generation);
`gistkv/scripts/nano_concurrency.py` (the concurrency sweeps). Unit tests:
`python gistkv/tests/test_cache_equivalence.py` + `test_hybrid_model_equivalence.py`.
