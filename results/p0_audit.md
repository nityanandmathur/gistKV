# P0 — VoxCPM architecture audit

Model pinned: **`openbmb/VoxCPM-0.5B`**, snapshot `f67d35a3848e0bec0fdb8c33e6fc92cf293ee72f`,
`architecture: voxcpm` (v1). Loaded with `optimize=False` (no torch.compile) so
internals are hookable. Evidence: `results/p0_audit/conditioning_trace.json`,
smoke test, and source reading of the installed `voxcpm==2.0.3` package.

Paths below are into the installed package
`.venv/lib/python3.12/site-packages/voxcpm/`.

## System shape

VoxCPM v1 = **two MiniCPM4 LM backbones** feeding a **per-patch local diffusion
head**, over a 16 kHz AudioVAE:

- `base_lm`  — MiniCPMModel, 24 layers (`model/voxcpm.py:137`).
- `residual_lm` — MiniCPMModel, **6** layers, acoustic residual (`model/voxcpm.py:145-149`).
- `feat_encoder` (`VoxCPMLocEnc`) — 4-layer *bidirectional, cache-free* per-patch encoder.
- `feat_decoder` (`UnifiedCFM` + `VoxCPMLocDiT`) — 4-layer *bidirectional, cache-free* per-patch flow-matching diffusion head.
- `audio_vae` — 16 kHz, `patch_size=2`, **1280 samples/patch = 80 ms = 12.5 patches/s**.

Backbone config (from `config.json`): hidden 1024, 16 attn heads, **2 KV heads
(GQA 8:1)**, head_dim 64, `use_mup=false`, `max_length=4096` patches.

## Q1 — Positional scheme: **RoPE (verified)**

`MiniCPMLongRoPE` (`modules/minicpm4/model.py:53`), LongRoPE/NTK scaling. In this
checkpoint `short_factor == long_factor` and all sequences (5 min ≈ 4096 patches +
text ≪ 32768) stay in the `short_factor` regime, so scaling is effectively fixed.

Positions are **absolute**: prefill uses `arange(0, seq_len)` (`model.py:369`);
decode writes each new KV at the absolute `position_id` (`model.py:196-197`) and
attends with a causal mask `arange(max_length) <= position_id` (`model.py:201`).
→ A sliding window needs **StreamingLLM-style re-indexing** (compacted positions,
not absolute t). Implemented in `gistkv/src/cache/positions.py` +
`manager.py`; unit-tested (`gistkv/tests/test_cache_equivalence.py`).

There **is already a KV cache**: `StaticKVCache` (`modules/minicpm4/cache.py`),
a preallocated `[2, L, B, H_kv, max_length, d]` buffer. (task.md expected *no*
cache — see DEVIATIONS.md.) **Consequence for `bench_memory`:** allocator bytes
are *flat* (preallocated to max_length) regardless of length, so per-stream memory
must be measured as *logically occupied* KV = `current_length × 15360 B`, not
`cuda.memory_allocated`. Our hybrid path swaps in a `CounterCache` that allocates
nothing, making occupancy real.

## Q2 — Where text prompt and reference audio enter: **prefix only**

Text tokens and (optional) reference/prompt-audio features are combined into one
embedding sequence and consumed **only at prefill** (`model/voxcpm.py:778-799`):
`combined_embed = text_mask·text_embed + feat_mask·feat_embed`, then
`base_lm(combined_embed)`. Reference audio enters as VAE features **prepended** to
the sequence (`voxcpm.py:656-676`); there is **no** cross-attention, FiLM, or
per-step re-injection of text/reference. During decode only the *generated* audio
patch is re-encoded and fed back (`curr_embed`, `voxcpm.py:827-852`).

→ **Sink = the entire prefill prefix** (text + audio_start + reference-audio
patches). Pinning all prefill positions preserves every global conditioning
signal. This holds for **both** backbones (`base_lm` and `residual_lm` share the
prefix structure).

## Q3 — Conditioning trace of the local diffusion head: **head is backbone-only**

The THINKING POINT in task.md: if the head reads anything beyond the current
patch's backbone hidden, the surgery is not backbone-only.

**Static:** `feat_decoder(mu=dit_hidden, cond=prefix_feat_cond, …)`
(`voxcpm.py:817`), where `dit_hidden = lm_to_dit_proj(lm_hidden) +
res_to_dit_proj(residual_hidden)` (`voxcpm.py:813-815`) is a projection of the
**current step's** two backbone hiddens, and `cond = prefix_feat_cond` is the
**immediately previous** predicted patch. `VoxCPMLocDiT.forward(x, mu, t, cond,
dt)` (`modules/locdit/local_dit.py:82`) runs a 4-layer **bidirectional,
cache-free** transformer over `[mu+t | cond | x]` — it never attends over backbone
KV history.

**Dynamic** (`results/p0_audit/conditioning_trace.json`, 20 steps hooked):
`mu`=[1,1024] and `cond`=[1,64,2] on every step (fixed size, do **not** grow with
step); estimator inputs fixed; `base_lm`/`residual_lm` positions increment by
exactly 1 in lockstep (27→32…). No head input carries a time dimension that grows
with generation.

→ **All global memory lives in the two backbone KV caches.** Compressing them
(sink+window, +gist) fully controls per-stream memory; the diffusion head, local
encoder, and VAE are untouched. The surgery target is exactly
`MiniCPMAttention.forward_step` + the cache, applied to `base_lm` **and**
`residual_lm`.

## Memory math (per stream, bf16)

| region | bytes/patch | note |
|--------|-------------|------|
| base_lm KV (24 L × 2 kv-heads × 64 × 2[k,v] × 2 B) | 12 288 | |
| residual_lm KV (6 L …) | 3 072 | |
| **total** | **15 360** | 15 KB/patch |

- Full attention: 5-min stream = 3750 patches → **57.6 MB** KV (grows O(t)).
- Sink+window (e.g. S≈prefix + W=512): bounded at `(S+W)·15360` → **O(1)** after warm-up.
- Gist add (P2): `d²·H·L·4` fp32 per stream — computed and checked ≤5% in P2.

## Max duration / stop-loss

`max_length=4096` patches → **327.68 s (5.46 min)** ceiling, but text tokens share
the same cache, so a full 5-min (300 s = 3750 patches) generation with a non-trivial
prompt needs `max_length` bumped (e.g. 5120). 5-min **is feasible** — no stop-loss
trigger; we bump `max_length` identically for all arms and log it.

## Implications for P1/P2

- P1 cache manager patches `base_lm` and `residual_lm` only. ✔ implemented + unit-tested.
- Sink = full prefill prefix; window = last W generated patches; RoPE re-indexed.
- P2 gist folds evicted KV per backbone layer; head/VAE remain frozen and untouched.
