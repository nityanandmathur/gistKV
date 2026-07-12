# P2 rung1 — windowed LoRA self-distillation: result + diagnosis

**Result: rung 1 did NOT close the gap.** WER on the long benchmark (n=3):

| arm | WER mean ± std | median |
|-----|----------------|--------|
| full attention | 0.418 ± 0.239 | 0.50 |
| training-free W256 | 0.796 ± 0.012 | 0.80 |
| **W256 + adaptation LoRA** | **0.791 ± 0.008** | 0.79 |

The LoRA moved WER 0.796 → 0.791 (within noise). The distillation val relMSE also
did not move (0.003 → 0.003).

**Why — the diagnosis (the valuable part).** The windowed-vs-full `dit_hidden`
conditioning gap is **negligible on short/medium** but **grows 10× with eviction
depth on long-form** (teacher-forced, W256, one 3.7-min item, 2752 audio positions):

| position bin | relMSE | cosine |
|--------------|--------|--------|
| first 25% | 0.013 | 0.993 |
| mid | 0.038 | 0.981 |
| last 25% | **0.139** | **0.929** |

Two consequences:
1. **The training data was too easy.** The 29 s teacher-generated examples have a
   ~0.003 conditioning gap — almost no eviction signal — so the LoRA had nothing to
   learn. A fair rung-1 needs long-form training data (gap up to 0.14).
2. **The deep-eviction gap is genuinely missing information.** At the last quarter of
   a long generation the windowed conditioning is only 93% aligned with full (relMSE
   0.14). That deficit is the evicted middle KV — information a **pure sink+window
   cannot hold**, so no amount of LoRA on the same window can recover it. The window
   can only reweight what it still sees.

**The exposure-bias multiplier.** Even the small early-position gap (0.013) is fed
back through ~3000 autoregressive steps, so per-step errors compound; combined with
the growing deep gap, windowed WER roughly doubles vs full (0.80 vs ~0.42).

**Conclusion.** Making an aggressive window quality-safe requires **supplying the
evicted information**, not just adapting to its absence. That is exactly the P2 gist:
fold the evicted KV into a compact, query-readable state S = Σ γᵗ kvᵀ (read via qᵀS)
so the deep-eviction conditioning gap closes. The gap-vs-depth curve above is the
quantitative target the gist must recover (relMSE 0.14 → ~0 at the tail).

Open alternative before/alongside the gist: a **long-form or free-running (scheduled-
sampling) rung-1 retry** — train on long examples and/or let the student generate
autoregressively and match the teacher's trajectory, which exposes the compounding the
teacher-forced loss hides. But even a perfect free-running loss on a pure window is
capped by the missing-information ceiling above; the gist attacks the root cause.

## Rung 2 — the gist: capacity check PASSED

Added the outer-product gist (`gistkv/src/train/gist_attn.py`): student attention =
exact softmax over [sink+window] PLUS a linear-attention readout over the evicted audio
`gist_out = φ(q)ᵀS / φ(q)ᵀz`, `S = Σγ^(i-j)φ(k_j)v_jᵀ`, combined via a learned per-head
`gate` (init 0 → starts identical to the training-free windowed student).

**Capacity check (overfit one long example, train gate+LoRA to match full dit_hidden):**

| | relMSE overall | relMSE tail-25% |
|-----|----------------|-----------------|
| baseline (gate=0 = windowed) | 0.070 | 0.139 |
| after training the gist | 0.002 | **0.003** |

**The deep-eviction gap closed 98% (0.139 → 0.003).** The gist is expressive enough to
recover the evicted information a pure window cannot hold — the mechanism works. This is
a necessary condition (if it couldn't overfit one example, no data would help); it did,
strongly. Next: generalization (train on a long-form corpus, close the gap on held-out)
and the real test — WER (does near-exact per-step conditioning stop the free-running
compounding that broke W256).
