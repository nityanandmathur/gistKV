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

P5 options (all off by default; the default path is unchanged):
  block_size   : evict whole blocks exactly like the nanovllm server (sink rounded up
                 to a block, window = ceil(W/block_size) most recent blocks).
  head_windows : per-KV-head window lengths (DuoAttention-style); physical window = W.
  kv_quant     : fake-quantize stored K/V ("fp8" | "int8" | "int4", see kv_quant.py).
  text_evict   : a shared TextEvictTracker that drops already-spoken text from the sink.
Block / head-window / text-evict options use absolute positions.
"""
import math
from typing import Callable, Optional
import torch
import torch.nn.functional as F

from .positions import apply_rope_single
from .kv_quant import fake_quant, bytes_per_value


class ThreeRegionCache:
    """Per-attention-layer three-region cache. Batch dim supported but P1 uses B=1."""

    def __init__(
        self,
        window: Optional[int],
        mode: str = "sink_window",
        position_mode: str = "compact",
        evict_callback: Optional[Callable[[torch.Tensor, torch.Tensor], None]] = None,
        block_size: Optional[int] = None,
        head_windows: Optional[list] = None,
        kv_quant: str = "none",
        quant_group: int = 32,
        text_evict=None,
    ):
        assert mode in ("full", "sink_window", "gist"), mode
        assert position_mode in ("compact", "absolute"), position_mode
        if block_size is not None or head_windows is not None or text_evict is not None:
            assert position_mode == "absolute", "block/head-window/text-evict options need absolute positions"
            assert mode != "full", "these options bound the cache; use mode sink_window or gist"
        if head_windows is not None:
            assert mode == "sink_window", "per-head windows are a training-free baseline (no gist)"
            assert block_size is None, "per-head windows use exact (token) windows"
            assert window == max(head_windows), "window must equal the largest per-head window"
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
        # P5 options
        self.block_size = block_size
        self.window_blocks = None if block_size is None else math.ceil(window / block_size)
        self.head_windows = None if head_windows is None else [int(w) for w in head_windows]
        self.kv_quant = kv_quant
        self.quant_group = quant_group
        self.text_evict = text_evict
        self.text_probe = False     # set by the installer on the probe layer
        self.text_commit = False    # set by the installer on base_lm layer 0
        self.sink_dropped = 0       # text positions dropped from the sink (text_evict)
        self._text_dropped_upto = None
        self._pinned_end = 0        # block mode: positions < this share a sink block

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

    def occupied_bytes(self, dtype_bytes: int = 2) -> int:
        """Logically occupied KV bytes (k + v) of this layer, honouring per-head windows
        and KV quantization."""
        if self.sink_k is None:
            return 0
        hkv, d = self.sink_k.size(1), self.sink_k.size(3)
        per_val = bytes_per_value(self.kv_quant, d, self.quant_group, dtype_bytes)
        if self.head_windows is None:
            positions = hkv * self.occupied
        else:
            positions = sum(self.S + min(self.win_len, w) for w in self.head_windows)
        return int(round(2 * d * per_val * positions))

    def next_pos(self) -> int:
        """Absolute position of the next token (absolute mode)."""
        return self.S + self.sink_dropped + self.n_evicted + self.win_len

    def reset(self):
        self.sink_k = self.sink_v = None
        self.win_k = self.win_v = None
        self.n_evicted = 0
        if self.gist is not None:      # P2: clear accumulated state, keep the trained gate
            self.gist.reset()
        self._sink_rope_k = None
        self.win_rope_k = None
        self.sink_dropped = 0
        self._text_dropped_upto = None
        self._pinned_end = 0

    # -- population ----------------------------------------------------------
    def set_sink(self, k: torch.Tensor, v: torch.Tensor):
        """Store the prefill KVs (pre-RoPE k, raw v) as the pinned sink."""
        self.sink_k = fake_quant(k.detach(), self.kv_quant, self.quant_group)
        self.sink_v = fake_quant(v.detach(), self.kv_quant, self.quant_group)
        self._sink_rope_k = None  # invalidate cached rotation
        if self.block_size is not None:
            self._pinned_end = math.ceil(self.S / self.block_size) * self.block_size
        if self.text_evict is not None:
            self.text_evict.on_prefill(self.S)

    def append_window(self, k: torch.Tensor, v: torch.Tensor, k_rot: torch.Tensor = None, pos: int = None):
        """Append one step's KV (pre-RoPE k, raw v; [B,Hkv,1,d]); evict if over W.

        `k_rot` (absolute mode) is the key already rotated at its fixed absolute
        position; it is kept in a parallel buffer so decode never re-rotates.
        `pos` (block mode) is the token's absolute position.
        """
        if self.block_size is not None and pos < self._pinned_end:
            # Server semantics: generated tokens that share the last prompt block are
            # pinned with it and never evicted -> they extend the sink.
            self.sink_k = torch.cat([self.sink_k, k], dim=2)
            self.sink_v = torch.cat([self.sink_v, v], dim=2)
            if k_rot is not None and self._sink_rope_k is not None:
                self._sink_rope_k = torch.cat([self._sink_rope_k, k_rot], dim=2)
            return
        if self.win_k is None:
            self.win_k, self.win_v = k, v
            self.win_rope_k = k_rot
        else:
            self.win_k = torch.cat([self.win_k, k], dim=2)
            self.win_v = torch.cat([self.win_v, v], dim=2)
            if k_rot is not None:
                self.win_rope_k = torch.cat([self.win_rope_k, k_rot], dim=2)
        if self.W is None:
            return
        if self.block_size is None:
            if self.win_len > self.W:
                self._evict_oldest()
        else:
            # Evict whole blocks: keep the `window_blocks` most recent blocks (incl. the
            # current one), exactly what nanovllm's BlockManager.evict_middle keeps.
            bs = self.block_size
            while self.win_len and (pos - self.win_len + 1) // bs <= pos // bs - self.window_blocks:
                self._evict_oldest()

    def _evict_oldest(self):
        ev_v = self.win_v[:, :, :1, :]
        if self.evict_callback is not None:  # P2 gist: fold the ROTATED evicted key
            ev_k_rot = self.win_rope_k[:, :, :1, :] if self.win_rope_k is not None else self.win_k[:, :, :1, :]
            self.evict_callback(ev_k_rot, ev_v)
        self.win_k = self.win_k[:, :, 1:, :].contiguous()
        self.win_v = self.win_v[:, :, 1:, :].contiguous()
        if self.win_rope_k is not None:
            self.win_rope_k = self.win_rope_k[:, :, 1:, :].contiguous()
        self.n_evicted += 1

    def apply_text_cutoff(self):
        """Drop sink text positions below the tracker's committed cutoff."""
        tr = self.text_evict
        if tr is None or tr.cutoff is None:
            return
        start = tr.span[0]
        if self._text_dropped_upto is None:
            self._text_dropped_upto = start
        n = tr.cutoff - self._text_dropped_upto
        if n <= 0:
            return
        keep = torch.cat([torch.arange(0, start), torch.arange(start + n, self.S)]).to(self.sink_k.device)
        self.sink_k = self.sink_k.index_select(2, keep)
        self.sink_v = self.sink_v.index_select(2, keep)
        if self._sink_rope_k is not None:
            self._sink_rope_k = self._sink_rope_k.index_select(2, keep)
        self.sink_dropped += n
        self._text_dropped_upto = tr.cutoff

    def text_probe_update(self, q_r: torch.Tensor, sink_keys: torch.Tensor):
        """Probe layer: propose a new text cutoff from where the query attends in the text."""
        tr = self.text_evict
        start, end = tr.span
        lo = self._text_dropped_upto if self._text_dropped_upto is not None else start
        n = end - lo
        if n <= 0:
            return
        kt = sink_keys[:, :, start:start + n]                              # [B,Hkv,n,d]
        rep = q_r.size(1) // kt.size(1)
        kt = kt.repeat_interleave(rep, dim=1)
        logits = (q_r.float() @ kt.float().transpose(-2, -1)) / q_r.size(-1) ** 0.5   # [B,Hq,1,n]
        probs = logits.softmax(-1).mean(dim=(0, 1, 2))                     # [n]
        tr.propose(probs, torch.arange(lo, end, device=probs.device))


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
    if cache.kv_quant != "none":   # the new token's K/V enter the cache quantized
        k = fake_quant(k, cache.kv_quant, cache.quant_group)
        v = fake_quant(v, cache.kv_quant, cache.quant_group)
    if cache.text_evict is not None:
        if cache.text_commit:
            cache.text_evict.commit()
        cache.apply_text_cutoff()
    S = cache.S
    if rope_emb is None:
        # No-RoPE backbone (e.g. VoxCPM2 residual_lm, residual_lm_no_rope=true):
        # keys carry no rotary phase, so store/attend raw with no rotation and no
        # position bookkeeping. Physical compaction is trivially correct here.
        cache.append_window(k, v, pos=cache.next_pos())
        if cache.text_probe:
            cache.text_probe_update(q, cache.sink_k)
        keys_r = _cat(cache.sink_k, cache.win_k)
        vals = _cat(cache.sink_v, cache.win_v)
        out = F.scaled_dot_product_attention(q, keys_r, vals, attn_mask=_head_window_mask(cache, q),
                                             enable_gqa=True)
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
        pos = cache.next_pos()                               # new token's absolute position
        pos_t = torch.tensor([pos], device=q.device)
        cache.append_window(k, v, apply_rope_single(k, pos_t, rope_emb), pos=pos)
        win_r = cache.win_rope_k
        q_r = apply_rope_single(q, pos_t, rope_emb)
        if cache.text_probe:
            cache.text_probe_update(q_r, cache._sink_rope_k)
    else:
        # Compact: window positions shift on eviction -> re-rotate the window each step.
        cache.append_window(k, v)
        n = cache.win_len
        win_pos = torch.arange(S, S + n, device=q.device)
        win_r = apply_rope_single(cache.win_k, win_pos, rope_emb)
        q_r = apply_rope_single(q, torch.tensor([S + n - 1], device=q.device), rope_emb)

    keys_r = _cat(cache._sink_rope_k, win_r)                 # [B,Hkv,S+n,d] rotated
    vals = _cat(cache.sink_v, cache.win_v)                    # [B,Hkv,S+n,d] raw

    # All cached keys are past-or-self of the single query -> plain (non-masked)
    # attention is exactly causal here. GQA handled by SDPA.
    out = F.scaled_dot_product_attention(q_r, keys_r, vals, attn_mask=_head_window_mask(cache, q_r),
                                         enable_gqa=True)

    if cache.mode == "gist" and cache.gist is not None:
        # P2: blend in the query-readable gist readout. Implemented in P2; the
        # hook exists here so the code path is stable. (gist_state.readout + gate)
        out = cache.gist.blend(out, q_r)
    return out


def _cat(sink, win):
    """Concatenate along positions; the window can be empty in block mode (tokens that
    share the last prompt block are pinned into the sink)."""
    return sink if win is None else torch.cat([sink, win], dim=2)


def _head_window_mask(cache: ThreeRegionCache, q: torch.Tensor):
    """[1,Hq,1,S+n] keep-mask for per-head windows (None when not configured)."""
    if cache.head_windows is None or cache.win_len == 0:
        return None
    n, S, hq = cache.win_len, cache.S, q.size(1)
    hkv = len(cache.head_windows)
    age = torch.arange(n - 1, -1, -1, device=q.device)
    hw = torch.tensor(cache.head_windows, device=q.device)
    keep = torch.cat([torch.ones(hkv, S, dtype=torch.bool, device=q.device),
                      age.view(1, n) < hw.view(hkv, 1)], dim=1)               # [Hkv, S+n]
    return keep.repeat_interleave(hq // hkv, dim=0).view(1, hq, 1, S + n)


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
