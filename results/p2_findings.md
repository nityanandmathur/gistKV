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

## Rung 2 — generalization: the gist transfers to held-out long examples

Trained the gist (gate + LoRA, W256, γ=1) on 50 long teacher-generated examples,
evaluated gap closure on **12 held-out** long examples (disjoint split):

| | relMSE (held-out) | tail-25% |
|-----|-------------------|----------|
| baseline (gate=0 = windowed) | 0.038 | 0.076 |
| gist (trained) | **0.0001** | **0.0001** |

The gist closes the held-out deep-eviction conditioning gap essentially completely — it
**generalizes**, not just overfits. (The held-out gap 0.076 is smaller than the single
3.7-min diagnostic's 0.14 because these examples are ~2 min — less eviction depth.)

**Caveat / next: WER is the arbiter.** A held-out teacher-forced relMSE of 0.0001 is
almost suspiciously clean; per rung-1's lesson, teacher-forced conditioning does not by
itself guarantee free-running quality. The decisive test is WER with the gist wired into
the autoregressive **decode** path (the incremental GistState). If the near-exact
per-step conditioning removes the free-running compounding, W256+gist WER should approach
full (0.80 → ~0.42). Building the decode integration + WER now.

## Rung 2 — decode path: WER blocked on an incremental-gist bug (honest status)

Wired the trained gist into the autoregressive decode (`gist_state.py` GistState +
`hybrid_attn.attach_gist_on_voxcpm`, into the P1 cache's evict/blend hooks). It loads
and generates, but **WER is garbage** on the long/mid benchmarks (~0.99), and a
gate-scale discriminator shows both gist-off (gate·0, WER 0.993) and gist-on (WER 0.987)
fail. So this is NOT exposure bias and NOT the gist mechanism — the **incremental decode
gist does not reproduce the validated parallel gist** (which closes the held-out gap to
relMSE 0.0001). Two facts localize it:
- The GistState fold/blend math is provably equal to the parallel linear-attention
  readout (derivation), and the parallel path is validated.
- The gist-trained LoRA is co-adapted to the gist, so it cannot run without a correct
  gist (gate·0 garbage is expected) — the test is gist-on, which is also garbage.

**Leading hypothesis:** the linear gist reads RoPE-**rotated** keys. Softmax attention
depends only on the *relative* rotation (so P1's decode-equivalence validation covers
it), but a linear feature map `φ(rotate(q))·φ(rotate(k))` depends on the *absolute*
rotation — any absolute-position convention difference between the parallel forward
(`apply_rotary_pos_emb` over `arange(L)`) and the incremental decode
(`apply_rope_single` at `S+n_evicted+win_len`) breaks the gist invisibly to softmax.

**Next (not yet done):** a direct parallel-vs-incremental equivalence unit test on the
gist attention output to locate the mismatch, then re-run WER. Until that passes, the
moat is validated at the **conditioning level** (the gist recovers the evicted info and
generalizes) but NOT yet demonstrated end-to-end in free-running generation.
