"""Three-region KV cache: pinned sink | (gist state) | sliding window.

Design (see docs and task.md Phase 1):
  - SINK: all prefill positions (text prompt + reference/prompt audio), pinned
    forever. Stored pre-RoPE.
  - WINDOW: the last W generated acoustic positions, exact attention. Stored
    pre-RoPE; RoPE applied fresh each step at compacted positions.
  - EVICTED: in P1 simply dropped. The on-evict callback hook exists now so P2's
    gist state (cache/gist_state.py) plugs in without touching this file.

Positions are re-indexed StreamingLLM-style: the retained keys occupy compacted
cache positions [0 .. S-1] (sink) then [S .. S+n-1] (window), and the current
query sits at position S+n-1. This keeps every relative distance <= S+W
regardless of how long generation has run.

The SAME `region_decode_step` used here is used by the model integration
(model/hybrid_attn.py), so the equivalence unit test exercises the deployed path.
"""
from typing import Callable, Optional
import torch
import torch.nn.functional as F

from .positions import apply_rope_single


class ThreeRegionCache:
    """Per-attention-layer three-region cache. Batch dim supported but P1 uses B=1."""

    def __init__(
        self,
        window: Optional[int],
        mode: str = "sink_window",
        position_mode: str = "compact",
        evict_callback: Optional[Callable[[torch.Tensor, torch.Tensor], None]] = None,
    ):
        assert mode in ("full", "sink_window", "gist"), mode
        assert position_mode in ("compact", "absolute"), position_mode
        # window=None means unbounded (full attention baseline through this path).
        self.W = None if mode == "full" else window
        self.mode = mode
        # "compact": window re-indexed right after the sink (StreamingLLM). "absolute":
        # retained keys keep their true positions (gap for the evicted middle), which
        # preserves VoxCPM's text->audio RoPE alignment on long-form.
        self.position_mode = position_mode
        self.sink_k = None  # [B, Hkv, S, d] pre-RoPE
        self.sink_v = None  # [B, Hkv, S, d] raw
        self.win_k = None   # [B, Hkv, n, d] pre-RoPE, n <= W
        self.win_v = None   # [B, Hkv, n, d] raw
        self.n_evicted = 0
        self.evict_callback = evict_callback  # P2: fold (k,v) into gist before dropping
        self.gist = None    # P2: GistState, attached externally
        self._sink_rope_k = None  # cached RoPE of the (fixed-position) sink keys
        self.win_rope_k = None    # absolute mode: pre-rotated window keys (positions fixed)

    # -- introspection -------------------------------------------------------
    @property
    def S(self) -> int:
        return 0 if self.sink_k is None else self.sink_k.size(2)

    @property
    def win_len(self) -> int:
        return 0 if self.win_k is None else self.win_k.size(2)

    @property
    def occupied(self) -> int:
        """Number of exact KV positions currently held (sink + window)."""
        return self.S + self.win_len

    def reset(self):
        self.sink_k = self.sink_v = None
        self.win_k = self.win_v = None
        self.n_evicted = 0
        if self.gist is not None:      # P2: clear accumulated state, keep the trained gate
            self.gist.reset()
        self._sink_rope_k = None
        self.win_rope_k = None

    # -- population ----------------------------------------------------------
    def set_sink(self, k: torch.Tensor, v: torch.Tensor):
        """Store the prefill KVs (pre-RoPE k, raw v) as the pinned sink."""
        self.sink_k = k.detach()
        self.sink_v = v.detach()
        self._sink_rope_k = None  # invalidate cached rotation

    def append_window(self, k: torch.Tensor, v: torch.Tensor, k_rot: torch.Tensor = None):
        """Append one step's KV (pre-RoPE k, raw v; [B,Hkv,1,d]); evict if over W.

        `k_rot` (absolute mode) is the key already rotated at its fixed absolute
        position; it is kept in a parallel buffer so decode never re-rotates.
        """
        if self.win_k is None:
            self.win_k, self.win_v = k, v
            self.win_rope_k = k_rot
        else:
            self.win_k = torch.cat([self.win_k, k], dim=2)
            self.win_v = torch.cat([self.win_v, v], dim=2)
            if k_rot is not None:
                self.win_rope_k = torch.cat([self.win_rope_k, k_rot], dim=2)
        if self.W is not None and self.win_len > self.W:
            ev_v = self.win_v[:, :, :1, :]
            if self.evict_callback is not None:  # P2 gist: fold the ROTATED evicted key
                ev_k_rot = self.win_rope_k[:, :, :1, :] if self.win_rope_k is not None else self.win_k[:, :, :1, :]
                self.evict_callback(ev_k_rot, ev_v)
            self.win_k = self.win_k[:, :, 1:, :].contiguous()
            self.win_v = self.win_v[:, :, 1:, :].contiguous()
            if self.win_rope_k is not None:
                self.win_rope_k = self.win_rope_k[:, :, 1:, :].contiguous()
            self.n_evicted += 1


def region_decode_step(
    cache: ThreeRegionCache,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rope_emb,
) -> torch.Tensor:
    """One decode step of three-region attention on PRE-RoPE q, k, v.

    Args:
        cache: the layer's ThreeRegionCache (sink must already be set).
        q: [B, Hq, 1, d] pre-RoPE query for the new token.
        k, v: [B, Hkv, 1, d] pre-RoPE key / raw value for the new token.
        rope_emb: MiniCPMLongRoPE for position -> (cos, sin).
    Returns:
        [B, Hq, 1, d] attention output (pre-o_proj).
    """
    S = cache.S
    if rope_emb is None:
        # No-RoPE backbone (e.g. VoxCPM2 residual_lm, residual_lm_no_rope=true):
        # keys carry no rotary phase, so store/attend raw with no rotation and no
        # position bookkeeping. Physical compaction is trivially correct here.
        cache.append_window(k, v)
        keys_r = torch.cat([cache.sink_k, cache.win_k], dim=2)
        vals = torch.cat([cache.sink_v, cache.win_v], dim=2)
        out = F.scaled_dot_product_attention(q, keys_r, vals, enable_gqa=True)
        if cache.mode == "gist" and cache.gist is not None:
            out = cache.gist.blend(out, q)
        return out
    # Sink positions (0..S-1) are fixed -> rotate once and cache.
    if cache._sink_rope_k is None:
        cache._sink_rope_k = apply_rope_single(cache.sink_k, torch.arange(S, device=q.device), rope_emb)

    if cache.position_mode == "absolute":
        # Absolute positions never move, so a key's rotation is final: rotate the
        # new key once at its true position and keep it (incremental, O(1)/step --
        # no re-rotating the whole window). This makes the bounded cache as fast as
        # the stock cache. "absolute" also preserves VoxCPM's text->audio RoPE phase.
        pos = S + cache.n_evicted + cache.win_len            # new token's absolute position
        pos_t = torch.tensor([pos], device=q.device)
        cache.append_window(k, v, apply_rope_single(k, pos_t, rope_emb))
        win_r = cache.win_rope_k
        q_r = apply_rope_single(q, pos_t, rope_emb)
    else:
        # Compact: window positions shift on eviction -> re-rotate the window each step.
        cache.append_window(k, v)
        n = cache.win_len
        win_pos = torch.arange(S, S + n, device=q.device)
        win_r = apply_rope_single(cache.win_k, win_pos, rope_emb)
        q_r = apply_rope_single(q, torch.tensor([S + n - 1], device=q.device), rope_emb)

    keys_r = torch.cat([cache._sink_rope_k, win_r], dim=2)   # [B,Hkv,S+n,d] rotated
    vals = torch.cat([cache.sink_v, cache.win_v], dim=2)      # [B,Hkv,S+n,d] raw

    # All cached keys are past-or-self of the single query -> plain (non-masked)
    # attention is exactly causal here. GQA handled by SDPA.
    out = F.scaled_dot_product_attention(q_r, keys_r, vals, enable_gqa=True)

    if cache.mode == "gist" and cache.gist is not None:
        # P2: blend in the query-readable gist readout. Implemented in P2; the
        # hook exists here so the code path is stable. (gist_state.readout + gate)
        out = cache.gist.blend(out, q_r)
    return out


class CounterCache:
    """Drop-in replacement for VoxCPM's StaticKVCache that allocates nothing.

    The backbone decode loop calls `.step()` for a position id and `.fill_caches()`
    after prefill. In the hybrid path the real KV lives in each layer's
    ThreeRegionCache, so this only needs to track a length/counter. This is what
    makes per-stream memory O(S+W) instead of O(max_length) preallocated.
    """

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.current_length = 0

    def get_layer_cache(self, layer_idx: int):
        return None  # hybrid attention ignores this

    def step(self) -> int:
        ret = self.current_length
        self.current_length += 1
        return ret

    def fill_caches(self, kv_caches):
        # kv_caches: list of (k, v) per layer from prefill; we only need the length.
        self.current_length = kv_caches[0][0].size(2)
