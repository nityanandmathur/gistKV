# GistKV bundle

Bounded-memory streaming TTS: pinned prompt sink + sliding window +
query-readable gist state, retrofit onto VoxCPM for high-concurrency serving.

## Results & status (start here)

- **[results/SUMMARY.md](results/SUMMARY.md)** — the full project arc + headline in one page.
- Findings: `results/p0_audit.md`, `results/p1_findings.md`, `results/serving_findings.md`,
  `results/concurrency_analysis.md`, `results/DEVIATIONS.md`.
- Docs (GitHub-Pages ready): `docs/p0_audit.html`, `docs/p1_results.html`, `docs/serving.html`.
- Code: `gistkv/` (cache surgery, eval harness, serving benchmarks); vendored
  VoxCPM + nanovllm-voxcpm with GistKV changes in `vendor/`. Artifacts on private
  HF dataset `nityanandmathur/gistkv-artifacts`.

**Headline.** P0: the diffusion head reads no KV history → surgery is backbone-only.
P1: sink+window is short-form-neutral (H1 ✓); **H2 falsified** — long-form drift is
an intrinsic VoxCPM instability (full attention runs away *more* than sink+window),
not the cache, so the P2 gist was not built. Compile of the diffusion head = 7.8× on
the plain stack (not compute-bound). P3: sink+window **KV eviction in nanovllm-voxcpm
→ 1.84× more concurrent 5-min streams (2.8× at 12-min)** on one B200, growing with
session length. Quality-safe bounded KV for high-concurrency serving.

## Contents

| File         | What it is                                                        |
|--------------|-------------------------------------------------------------------|
| `docs/index.html` | Research-paper-style page: need, hypotheses (H1/H2/H3), mechanism diagrams, goals, decision tree, risks, references. Open in any browser. |
| `task.md`    | Implementation plan for Claude Code: phases P0–P3, repo layout, stop-losses, thinking points, fallbacks A0–A3, engineering rules. |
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
