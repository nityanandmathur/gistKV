# P4 · Contextual TTS at bounded memory (VoxCPM2)

**Task (#10).** Make context-aware TTS cost the same per-stream KV / concurrency as context-*free*
TTS, by compressing the context into the gist. The stretch goal: *"adding context is free."*

**Why VoxCPM2.** v2 has a native context budget (ref-audio prefix `[103, ref-audio, 104]` + control
instruction text) and a `merge_prompt_cache` path that re-prefills the *entire* accumulated history
every turn — O(n) recompute and monotonic KV growth. That is exactly what a gist replaces.

## Plan → verify

1. **Pin the identity/style prefix in the sink** (ref-audio + control), never evict → verify: clone/
   styled generation with bounded KV matches full-context speaker-sim/style at the *incremental* KV
   of a zero-shot stream.
2. **Replace `merge_prompt_cache` O(n) re-prefill with a gist-append** → verify: an N-turn conversation
   holds constant per-stream KV and constant per-turn latency (no O(n) re-prefill).
3. **Concurrency**: contextual streams admit at the same rate as non-contextual streams.
4. (if pinning+gist-append lose fidelity) train a small gist compressor to reconstruct the contextual
   conditioning.

## Honest prior (from v1, `results/serving_findings.md`)
On VoxCPM v1 + LibriTTS read speech, adjacency-based *content*-continuity was **noise-dominated**
(control +17% mean but 7/16 wins). The *compression mechanism* held (gist reproduced long-prompt
quality at O(1), +42%). So this PR tests whether v2 + its native context tokens + expressive prompts
make the content benefit real, and whether the bounded-memory reproduction holds on v2.

## Outcome

**Honest reality check (measured before building the gist-append).** The short-utterance "memory moat"
is narrower than hoped, because short-utt TTS is **decode-compute-bound**:

- **Multi-turn context growth (measured):** v2 `merge_prompt_cache` accumulates every turn → context KV
  grows O(n): **0.4 → 74 MB over 80 turns** (185×). Real, but…
- **…it doesn't bind concurrency on a fat GPU.** Even a 30-min context (415 MB) × the ~128 short-utt
  compute ceiling = 53 GB ≪ 170 GB. Context memory binds only past **~90-min calls** (B200), or on
  memory-tight / very-high-throughput serving.
- **Re-prefill is latency-cheap.** Per-turn latency tracks *utterance length*, not context (turn 60:
  5.8 s for a 10.6 s utt; turn 80: 0.74 s for 1.1 s) — the diffusion **decode dominates**, so the O(n)
  re-prefill doesn't hurt single-call latency.
- **What survives as a real win:** the re-prefill wastes **O(n²) cumulative FLOPs** (turn 80 re-prefills
  2007 patches to add ~15). The gist-append eliminates that → ~halves per-turn *compute* at long call
  lengths (a **throughput** win) + bounds memory. So the moat is genuine for **long-context /
  high-throughput** voice agents, thin for typical short calls.

**Bottom line:** context-gist is the right *mechanism* (O(1) memory + O(1) prefill per turn), but its
payoff is regime-dependent — it needs a **continuous-batching throughput** benchmark on long calls to
size, not the single-stream static numbers above. Decision pending: build the gist-append and prove it
in the long-context/high-throughput regime, vs. concentrate the moat on long-form (PR #1, where the gist
clearly wins).

### Multi-turn context growth (full-context baseline)

| turns | accumulated context | KV/stream | per-turn latency |
|-------|--------------------|-----------|------------------|
| 1 | 11 patches | 0.4 MB | tracks utterance length, |
| 40 | 724 patches | 26.7 MB | **not** context — the diffusion |
| 80 | 2007 patches | 74.0 MB | decode dominates each turn |

_Below: original plan; builds on the v2 bounded-cache wiring from `p4-concurrency` (PR #1)._

| step | metric | full-context | pinned + gist | verdict |
|------|--------|--------------|---------------|---------|
| 1 · pin ref/control sink | spk-sim, style match | _pending_ | _pending_ | |
| 2 · gist-append multi-turn | per-turn KV, latency | _pending (O(n))_ | _pending (O(1)?)_ | |
| 3 · concurrency parity | streams contextual vs zero-shot | _pending_ | _pending_ | |
