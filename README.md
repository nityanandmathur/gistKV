# GistKV bundle

Bounded-memory streaming TTS: pinned prompt sink + sliding window +
query-readable gist state, retrofit onto VoxCPM for high-concurrency serving.

## Results & status (start here)

- **[docs/results.html](docs/results.html)** — the paper-ready results overview (start here).
- **[results/SUMMARY.md](results/SUMMARY.md)** — the full project arc + headline in one page.
- Findings: `results/p0_audit.md`, `results/p1_findings.md`, `results/serving_findings.md`,
  **`results/p2_findings.md`** (the gist), **`results/voxcpm2_findings.md`** (P4), `results/concurrency_analysis.md`, `results/DEVIATIONS.md`.
- Docs (GitHub-Pages ready): `docs/index.html`, `docs/results.html`, `docs/p0_audit.html`, `docs/p1_results.html`,
  `docs/serving.html`, **`docs/p2_gist.html`**.
- Code: `gistkv/` (cache surgery, eval harness, serving benchmarks, **`gistkv/src/train/`
  windowed self-distillation + gist**); vendored VoxCPM + nanovllm-voxcpm with GistKV
  changes in `vendor/`. Artifacts on private HF dataset `nityanandmathur/gistkv-artifacts`.

**Headline.** P0: the diffusion head reads no KV history → surgery is backbone-only.
P1/P3: sink+window **KV eviction in nanovllm-voxcpm → 1.7–2.8× more concurrent long-form
streams** on one B200 (measured up to 896 concurrent), growing with session length — but
the quality is a **smooth frontier, not free**: WER degrades monotonically as the window
shrinks (W1024 ≈ 0.52, the aggressive W256 = 0.82, broken). The frontier proved *why*:
the evicted KV carries information the model uses, and it grows with eviction depth
(relMSE 0.01→0.14 tail).

**P2 — the moat (demonstrated end-to-end, partial).** That frontier is a well-posed ML
target: make the aggressive window quality-safe by **supplying the evicted information**.
Higher-rank LoRA can't (the info isn't in the window at any rank); the **gist** — fold
evicted KV into a fixed-size query-readable state `S = Σ γᵗ·kvᵀ`, read via `qᵀS` — can.
The chain, all validated: the gist recovers the evicted conditioning near-perfectly and
**generalizes** to held-out long-form (relMSE 0.0001); the **O(1) decode is exact**
(equivalence 1e-4; the gist state is only **0.80 MB/stream, +3% memory**); free-running
failure was **over-reliance** (co-adaptation → drift amplification, WER 0.99), fixed by
reading the gist as a **bounded correction** (gate-only) + **DAgger** on the model's own
generations. **Headline (matched, gist pooled n=12): the gist Pareto-DOMINATES pure
bounded-KV.** At W256 (2.8× concurrency) the gist scores **WER 0.57**, matching-or-beating
every pure-windowing operating point — W256 0.86, W512 0.72, W768 0.63, W1024 0.68 — while
running at the *highest* concurrency and adding only 3% memory. So the gist delivers **both
more concurrency and better quality** than pure bounded KV (≈1.3× more concurrency at equal
quality, or strictly better quality at the same footprint); best runs (0.33) reach full's
median. Not yet at full's mean (0.57 vs 0.32) — and we **rigorously characterized why**:
compression is sufficient (linear / multi-γ / faithful-landmark gists all tie ~79% teacher-forced),
but the adaptive *read* is the untamable bottleneck — every robustifier (noise-aug, scheduled
sampling, DAgger round-2, differentiable K-step rollout) and even a **scaled full fine-tune on
45 hr** (free-running WER stayed ~0.81) fails to close it. **Parity is an architecture problem, not
a training one.** The gist dominates the deployable bounded-KV regime. Full arc in
`results/p2_findings.md`, `docs/p2_gist.html`, `docs/results.html`.

**Where it applies, and what's next.** The gist is a long-form *memory* lever: short utterances
(≤~15 s) are ~1 KV block and **compute-bound**, so neither the gist nor a smaller window helps them
(W256 ≈ 20 s is a hard quality floor; block_size 256 is a hard flash-attn kernel floor). Two
follow-ons: a **context-aware** framing — the gist reproduces long-*prompt* quality at O(1) memory
(+42%), though content-continuity is unresolved in read audiobook speech (needs expressive data) —
and a port to **VoxCPM2** (P4, in progress): the diffusion head still reads no KV so the gist ports
backbone-only, per-stream KV is 302 MB (4.8× v1), and the payoff is larger. See
`results/voxcpm2_findings.md`, `docs/results.html`.

## P5 — the VoxCPM2 paper push (code ready, not yet run)

Target: Interspeech 2027 (`docs/publication.html`). Every GPU experiment, with its exact commands,
hardware, outputs and pre-registered pass criterion, is in `gistkv/experiments/experiments.yaml`
(rendered as `docs/experiments.html`; ≈130 GPU-hours estimated). Metric definitions: `EVALS.md`
§"P5 statistics".

```sh
python -m pytest gistkv/tests/unit -q                     # CPU: real vendored code on tiny models, no GPU
python -m pytest gistkv/tests/gpu -q -x                   # GPU gate (experiment E1)
python gistkv/scripts/run_experiment.py list              # run order, cost, dependencies
python gistkv/scripts/run_experiment.py run E2 --ngpu 8   # logs + success markers under runs/p5/
```

New code: `gistkv/src/eval/{stats,runaway,utmos,listening,head_probe,sets}.py`, cache options
(`kv_quant`, block windows, per-head windows, H2O/TOVA `scored`, spoken-text eviction), the v2 gist
(`train/windowed_mask.conditioning_forward_v2`, block masks, `scripts/p5_v2_*`), and the in-server
gist + admission reservation in `vendor/nanovllm-voxcpm` (see `vendor/VENDOR.md`).

## Contents

| File         | What it is                                                        |
|--------------|-------------------------------------------------------------------|
| `docs/index.html` | Research-paper-style page: need, hypotheses (H1/H2/H3), mechanism diagrams, goals, decision tree, risks, references. Open in any browser. |
| `task.md`    | Implementation plan for Claude Code: phases P0–P3, repo layout, stop-losses, thinking points, fallbacks A0–A3, engineering rules. Kept local: it is gitignored, so it is not in the repository. |
| `EVALS.md`   | Exact metric definitions, fixed eval sets, and pre-registered pass/fail bands. Nothing gets measured that isn't defined here. |

## How to use

1. Read `index.html` (the "why" and the decision tree).
2. Point Claude Code at the repo with `task.md` as the driving document and
   `EVALS.md` alongside it.
3. Order is load-bearing: P0 (instrument) → P1 (training-free sink+window,
   test H1/H2) → gate → P2 (gist distillation, test H3) → P3 (ablation +
   write-up). Do not start P2 before the H2 gate result exists.

## The one-paragraph version

Streaming TTS concurrency is capped by per-stream KV memory. TTS's global
information lives in a bounded prefix (text + reference audio), so pin it,
keep a small exact window of recent audio, and fold everything evicted into a
decayed outer-product state S = Σ γᵗkvᵀ that queries read via qᵀS. Phase 1
tests whether the prefix + window alone is enough (if yes: ship it, negative-
result paper). Phase 2 tests whether the query-readable gist fixes the
long-form drift Phase 1 exposes. Either branch is a publishable answer to
"how much global context does streaming TTS actually need."

## Hard limits already agreed

- P2 compute cap: 2,000 B200-GPU-hours total including ablations.
- Two H1′ retry iterations max.
- H3 floor: <30% drift recovery after fallback A0–A2 → convert to
  measurement paper.
