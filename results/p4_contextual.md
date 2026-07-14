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

_In progress — updated as each step lands. Builds on the v2 bounded-cache wiring from the
`p4-concurrency` branch (PR #1)._

| step | metric | full-context | pinned + gist | verdict |
|------|--------|--------------|---------------|---------|
| 1 · pin ref/control sink | spk-sim, style match | _pending_ | _pending_ | |
| 2 · gist-append multi-turn | per-turn KV, latency | _pending (O(n))_ | _pending (O(1)?)_ | |
| 3 · concurrency parity | streams contextual vs zero-shot | _pending_ | _pending_ | |
