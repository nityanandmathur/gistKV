"""Install the three-region cache into VoxCPM's MiniCPM backbones.

We monkeypatch each attention module's `forward` (prefill -> stash pinned sink)
and `forward_step` (decode -> three-region attention), and swap the model's
`StaticKVCache` for a non-allocating `CounterCache`. Weights are untouched; this
is purely a cache-manager + attention-path change (P1 is training-free).

Apply to `base_lm` AND `residual_lm` (both carry KV history; the diffusion head,
local encoder, and VAE are backbone-external — see results/p0_audit.md).
"""
import types
import torch
import torch.nn.functional as F

from voxcpm.modules.minicpm4.model import apply_rotary_pos_emb
from ..cache.manager import ThreeRegionCache, region_decode_step, CounterCache
from ..cache.scored import ScoredCache, scored_decode_step


def _hybrid_prefill(self, hidden_states, position_emb, is_causal):
    """Prefill attention == original MiniCPMAttention.forward, plus: stash the
    pre-RoPE keys / raw values of ALL prefill positions as the pinned sink."""
    bsz, q_len, _ = hidden_states.size()
    q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    self._region_cache.set_sink(k, v)  # pre-RoPE k, raw v

    if position_emb is not None:
        cos, sin = position_emb
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)
    out = out.transpose(1, 2).contiguous().reshape(bsz, q_len, self.num_heads * self.head_dim)
    return self.o_proj(out), (k, v)


def _hybrid_step(self, hidden_states, position_emb, position_id, kv_cache):
    """Decode attention: three-region. Ignores the absolute position_emb/kv_cache
    that the backbone passes in; uses compacted positions from the region cache."""
    bsz, _ = hidden_states.size()
    q = self.q_proj(hidden_states).view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)
    k = self.k_proj(hidden_states).view(bsz, 1, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, 1, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    step = scored_decode_step if isinstance(self._region_cache, ScoredCache) else region_decode_step
    out = step(self._region_cache, q, k, v, self._rope_emb)  # [B,Hq,1,d]
    out = out.transpose(1, 2).contiguous().reshape(bsz, self.num_heads * self.head_dim)
    return self.o_proj(out)


def install_hybrid_cache(minicpm_model, window, mode="sink_window", position_mode="compact", evict_factory=None,
                         head_windows=None, policy="h2o", recent=None, **cache_kw):
    """Patch one MiniCPMModel in place. `evict_factory(attn) -> callback` lets P2
    attach a per-layer gist-fold hook to each layer's cache.

    mode "scored": H2O/TOVA baseline (ScoredCache, budget = window; `policy`, `recent`).
    head_windows: per-layer list of per-KV-head windows (window := max over the layer).
    cache_kw: block_size, kv_quant, quant_group, text_evict -> ThreeRegionCache."""
    rope_emb = minicpm_model.rope_emb  # None for a no-RoPE backbone (VoxCPM2 residual_lm)
    if head_windows is not None:
        assert len(head_windows) == len(minicpm_model.layers), "one head-window list per layer"
    for i, layer in enumerate(minicpm_model.layers):
        attn = layer.self_attn
        cb = evict_factory(attn) if evict_factory is not None else None
        if mode == "scored":
            assert not cache_kw and head_windows is None, "scored mode takes only policy/recent"
            attn._region_cache = ScoredCache(budget=window, policy=policy, recent=recent)
        else:
            hw = None if head_windows is None else head_windows[i]
            attn._region_cache = ThreeRegionCache(window=window if hw is None else max(hw), mode=mode,
                                                  position_mode=position_mode, evict_callback=cb,
                                                  head_windows=hw, **cache_kw)
        attn._rope_emb = rope_emb
        attn.forward = types.MethodType(_hybrid_prefill, attn)
        attn.forward_step = types.MethodType(_hybrid_step, attn)
    minicpm_model.kv_cache = CounterCache(minicpm_model.config.num_hidden_layers)
    minicpm_model._hybrid_mode = mode
    minicpm_model._hybrid_window = window
    return minicpm_model


def reset_hybrid_caches(minicpm_model):
    """Clear sink+window+gist between generations (sink is repopulated at prefill)."""
    for layer in minicpm_model.layers:
        layer.self_attn._region_cache.reset()
    if isinstance(minicpm_model.kv_cache, CounterCache):
        minicpm_model.kv_cache.current_length = 0


def install_on_voxcpm(tts_model, window, mode="sink_window", position_mode="compact",
                     window_residual=None, evict_factory=None, head_windows=None, text_probe_layer=None,
                     **cache_kw):
    """Install the hybrid cache on both VoxCPM backbones.

    head_windows: {"base_lm": [[w per kv head] per layer], "residual_lm": [...]}.
    cache_kw (block_size, kv_quant, quant_group, text_evict, policy, recent) apply to both.
    With text_evict, base_lm layer `text_probe_layer` (default: middle) estimates progress."""
    hw = head_windows or {}
    install_hybrid_cache(tts_model.base_lm, window, mode, position_mode, evict_factory,
                         head_windows=hw.get("base_lm"), **cache_kw)
    install_hybrid_cache(tts_model.residual_lm, window if window_residual is None else window_residual,
                         mode, position_mode, evict_factory, head_windows=hw.get("residual_lm"), **cache_kw)
    if cache_kw.get("text_evict") is not None:
        layers = tts_model.base_lm.layers
        probe = len(layers) // 2 if text_probe_layer is None else text_probe_layer
        layers[0].self_attn._region_cache.text_commit = True
        layers[probe].self_attn._region_cache.text_probe = True
    tts_model._gistkv_installed = {"window": window, "mode": mode, "position_mode": position_mode,
                                   "window_residual": window_residual,
                                   **{k: v for k, v in cache_kw.items() if k != "text_evict"}}
    return tts_model


def reset_on_voxcpm(tts_model):
    reset_hybrid_caches(tts_model.base_lm)
    reset_hybrid_caches(tts_model.residual_lm)


def attach_gist_on_voxcpm(tts_model, gate_list, window, gamma=1.0):
    """P2: attach a per-layer decode-path GistState (from cache/gist_state.py) to each
    backbone attention's ThreeRegionCache. Requires the caches to already be installed
    with mode='gist' (install_on_voxcpm(..., mode='gist')). `gate_list` is the trained
    per-layer gate, in base_lm-then-residual_lm order (as gist_gate_params yields)."""
    import os
    from ..cache.gist_state import GistState
    scale = float(os.environ.get("GIST_GATE_SCALE", "1.0"))   # debug knob: 0 => gist off
    layers = list(tts_model.base_lm.layers) + list(tts_model.residual_lm.layers)
    assert len(gate_list) == len(layers), f"{len(gate_list)} gates vs {len(layers)} layers"
    dev = next(tts_model.base_lm.parameters()).device
    dt = next(tts_model.base_lm.parameters()).dtype
    for layer, gate in zip(layers, gate_list):
        attn = layer.self_attn
        cache = attn._region_cache
        gist = GistState(gate.to(dev, dt) * scale, attn.num_key_value_heads, attn.num_heads, attn.head_dim, gamma=gamma)
        cache.gist = gist
        cache.evict_callback = (lambda g, w: (lambda k, v: g.fold(k, v, w)))(gist, window)
    return tts_model


def cache_occupancy_bytes(tts_model, dtype_bytes=2):
    """Live occupied-KV bytes across both backbones (sink + window), bf16 by default."""
    total = 0
    for lm in (tts_model.base_lm, tts_model.residual_lm):
        for layer in lm.layers:
            # per position: k + v, each n_kv_heads * head_dim (quant / per-head aware)
            total += layer.self_attn._region_cache.occupied_bytes(dtype_bytes)
    return total


def gist_state_bytes(tts_model):
    """Bytes of the attached decode gist states (S + z per layer), 0 if none."""
    total = 0
    for lm in (tts_model.base_lm, tts_model.residual_lm):
        for layer in lm.layers:
            g = layer.self_attn._region_cache.gist
            if g is not None and g.S is not None:
                total += g.S.numel() * g.S.element_size() + g.z.numel() * g.z.element_size()
    return total
