# VoxCPM2 architecture — deep dive (P4 setup)

From a fan-out exploration of the vendored VoxCPM2-first codebase (`vendor/VoxCPM/src/voxcpm`) +
downloaded `openbmb/VoxCPM2` config. All claims cite `file:line`. (Note: no separate "VoxCPM1.5"
model/checkpoint exists in this vendor tree — only VoxCPM2 and v1 (VoxCPM-0.5B). A "1.5" would be a
checkpoint not present here.)

## Key numbers: VoxCPM2 vs v1

| | VoxCPM2 | VoxCPM v1 |
|---|---------|-----------|
| base_lm | hidden 2048, **28 layers**, 16 attn / **2 KV** heads, **head_dim 128** | hidden 1024, 24 layers, 16/2, head_dim 64 |
| residual_lm | **8 layers, no-RoPE** (`residual_lm_no_rope`) | 6 layers (RoPE) |
| max_position / runtime max_length | 32768 / **8192** | 32768 / 4096 |
| patch_size → **LM token rate** | 4 → **6.25 Hz** | 2 → 12.5 Hz |
| FSQ latent dim | 512 | 256 |
| AudioVAE | v2: 16k→**48k super-res** decoder, 25 Hz frames | v1: symmetric 16k |
| **per-stream backbone KV (preallocated)** | **~302 MB** (base 234.9 + residual 67.1) | ~63 MB |
| weights | LM 2.29 B ≈ **4.58 GB** bf16 + VAE 377 MB | ~1 GB |

v2 is a **4.8× fatter** per-stream KV (head_dim 128, more layers, 2× max_length). Lower token rate
(6.25 Hz) buys more audio-time per token but does **not** reduce bytes/second.

## The one fact the whole mechanism rests on — re-verified for v2

**The v2 diffusion head reads NO backbone KV history.** `VoxCPMLocDiTV2` runs its own cache-less
`MiniCPMModel`, `is_causal=False`, fresh per patch (`local_dit_v2.py:80,112`); its conditioning
(`mu`/`cond`) is current-step product (`voxcpm2.py:1084-1086,1102`), never accumulated K/V. So
**KV surgery stays strictly confined to base_lm + residual_lm** — evicting/compressing backbone KV
cannot corrupt per-patch decode. This is the v1 assumption, confirmed in v2.

## Gist applicability: PORTS, backbone-only, even cleaner

Attaches to the same two objects as v1 — `base_lm.kv_cache`, `residual_lm.kv_cache` (both
`StaticKVCache`, `cache.py:19-28`). Three sites: `fill_caches` prefill (`cache.py:42-47`),
`forward_step` write+read/mask (`model.py:196-214`), `step()` position bookkeeping (`cache.py:34-40`).

What changes vs v1:
1. **Two backbones gisted in lockstep** — they prefill to identical length and step together
   (`voxcpm2.py:1073-1080,1117-1125`); one shared position policy, index-aligned.
2. **residual_lm is no-RoPE → EASIER** (`model.py:348-349`): physical compaction needs **no position
   remap** (attention only cares about the causal mask).
3. **base_lm is longrope, keys post-RoPE** (`model.py:190-197`): physical compaction needs re-indexing
   surviving positions (or store pre-RoPE keys). This is the one hard part.
4. **New pinned region in clone modes**: `_make_ref_prefix` puts `[103, ref-audio, 104]` at the FRONT
   (`voxcpm2.py:885-928,429-459`) — voice identity → pin in the sink alongside text.
5. **CFG caveat**: CFG zeros `mu`, keeps `cond`, and amplifies the mu delta (`unified_cfm.py:104-115`);
   the gist perturbs exactly `mu` → **validate gist quality under CFG (cfg 2.0), not the conditional pass alone.**

**The sharp edge (two wins, different cost):** masking the SDPA `attn_mask` bounds **compute** only —
it does NOT free the preallocated 302 MB buffer. The real memory/concurrency win needs a **physically
smaller buffer** (`S = sink+window+gist`, e.g. ~512 slots) + compaction, which reintroduces the base_lm
RoPE-reindex. **The moat is the physically-bounded buffer, not masking.**

## Concurrency: v2 native long-context makes it WORSE, so the gist is still needed

**#1 gating unknown:** `setup_cache` is hardcoded `batch=1` (`voxcpm2.py:184,199`). The serving model
is a fork:
- **Shared weights + batched KV dim** → KV-bound (~(80−5)/0.30 ≈ **248 streams** on 80 GB) → gist
  directly multiplies concurrency. ✓
- **Model-replica per stream** → weights-bound (~16 streams) → **gist does nothing.** ✗

**Resolve this first** (our v1 serving used nanovllm paged/batched KV — the good path; confirm for v2).

Assuming the batched-KV path:

| regime | binding constraint | what the gist buys |
|--------|--------------------|--------------------|
| **short (≤10 s, ~300–400 slots)** | the **302 MB preallocation**, not real usage | right-size buffer to ~512 slots (~19 MB) → **~16× fewer bytes, LOSSLESS** (window covers whole utt). No compression needed. |
| **medium (30–90 s, ~200–560 slots)** | same (preallocation) | same — bounded buffer is lossless; concurrency ↑ |
| **long (multi-min, or multi-turn `merge_prompt_cache`)** | the **8192 wall** (`cache.py:35` "KV cache is full") + O(n) re-prefill (`voxcpm2.py:756-786`) | gist is **load-bearing for capability**: exceed 8192, O(1) per turn, bounded per-stream memory |

**v2 native long-context does NOT solve concurrency** — 2× max_length + 4.8× fatter KV = 302 MB/stream
vs v1's 63 MB → *fewer* concurrent streams. So step 1 (bound the KV) is still needed, payoff larger.

## Plan — Step 1 (gist on v2), Step 2 (contextual TTS)

**Step 1** (verifiable): bounded `StaticKVCache` (physical `S = sink+window+gist`); short/medium →
show lossless right-sizing (WER ≈ full, spk-sim ≥ 0.99) + concurrency ↑; long → generation exceeds
8192 without crash, drift bounded. Start **training-free** (StreamingLLM sink+window, then mean/attn-pool
gist); add a learned compressor only if quality regresses. Evaluate under CFG. **First resolve the
batch=1 serving question.**

**Step 2** (only if step 1 shows bounding degrades contextual fidelity): pin the ref-audio/control
prefix in the sink (never evict) + replace `merge_prompt_cache` O(n) re-prefill with a **gist-append**
→ N-turn conversation costs the same KV as turn 1 → "adding context is free" in memory + concurrency.

**Headline verdict:** VoxCPM2 is a **better vehicle for the moat than v1** — the enabler (diffusion head
reads no KV) holds, the payoff is 4.8× larger, one backbone (residual, no-RoPE) is easier. Step 1 is the
most promising and still-necessary play; step 2 is the follow-on for contextual TTS.
