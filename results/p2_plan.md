# P2 rung1 — windowed self-distillation (make an aggressive window quality-safe)

**Motivation (from the training-free frontier).** P3 proved bounded KV gives 1.7–2.8×
concurrency but the quality frontier is monotonic — W256 (the 2.8× point) is broken
(WER 0.82) because the evicted KV carries information the model uses. The frontier IS
the evidence that the ML problem is well-posed: *make W256 match full-attention quality*.
Success ⇒ the memory win applies at every evicting duration ⇒ O(1)-KV streaming TTS.

**Hypothesis.** The frontier degradation is mostly an **adaptation gap** — VoxCPM was
trained with full attention, so late patches are surprised when context is evicted. A
LoRA fine-tune under the windowed mask should close it.

**Method (self-distillation, teacher-generated).**
- Teacher = full-attention VoxCPM backbone (LoRA off, no mask).
- Student = same backbone + LoRA + a W=256 sink(text-prefix)+window(last-256) mask.
- Target = the teacher's per-patch `dit_hidden` (the DiT conditioning `mu`, [B,T,1024]);
  train LoRA (q/k/v/o on both backbones, r=16) to match it. fp32 masked MSE, only on
  the audio (loss_mask) positions.
- Data: the teacher generates audio for 450 diverse public-domain paragraphs (median
  29 s ≈ 366 patches, 75% long enough that W256 evicts). No ground-truth audio.

**Harness (built + validated).**
- `gistkv/src/train/windowed_mask.py` — parallel sink+window mask + `dit_hidden`
  conditioning forward. Unit test: windowed(W≥L) == full causal (err 0.0), small W
  differs (2.24). ✓
- `gistkv/scripts/p2_gen_teacher_data.py` — teacher data-gen (shardable).
- `gistkv/scripts/p2_distill.py` — the distillation loop (teacher/student toggle via
  LoRALinear.set_enabled; `from_local(training=True)` freezes all but LoRA).

**Success criteria (pre-registered).**
1. Training signal: relMSE(windowed vs full) drops materially with training (proxy).
2. **The real test — WER**: generate with student (LoRA + windowed decode via P1's
   hybrid_attn, absolute positions) on the eval set; compare to full and to
   training-free W256 (0.82). Win = W256+LoRA WER approaches full (~0.3–0.5), i.e.
   closes most of the 0.82→0.33 gap.

**Escalation.** If MSE drops but WER doesn't (teacher-forced/free-running gap from
compounding autoregressive errors), that motivates rung 2 (learned gist memory) or a
free-running/scheduled-sampling distillation loss — a real finding either way.

**Caveats.** Teacher-forced MSE can be small while free-running generation still
diverges (exposure bias). Training examples are medium (29 s); the frontier problem is
at 4.3 min — the windowed skill should transfer, but long-form eval is the check.
