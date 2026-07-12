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

    out = region_decode_step(self._region_cache, q, k, v, self._rope_emb)  # [B,Hq,1,d]
    out = out.transpose(1, 2).contiguous().reshape(bsz, self.num_heads * self.head_dim)
    return self.o_proj(out)


def install_hybrid_cache(minicpm_model, window, mode="sink_window", position_mode="compact", evict_factory=None):
    """Patch one MiniCPMModel in place. `evict_factory(attn) -> callback` lets P2
    attach a per-layer gist-fold hook to each layer's cache."""
    rope_emb = minicpm_model.rope_emb
    assert rope_emb is not None, "hybrid cache assumes RoPE backbone"
    for layer in minicpm_model.layers:
        attn = layer.self_attn
        cb = evict_factory(attn) if evict_factory is not None else None
        attn._region_cache = ThreeRegionCache(window=window, mode=mode, position_mode=position_mode, evict_callback=cb)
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
                     window_residual=None, evict_factory=None):
    """Install the hybrid cache on both VoxCPM backbones."""
    install_hybrid_cache(tts_model.base_lm, window, mode, position_mode, evict_factory)
    install_hybrid_cache(tts_model.residual_lm, window if window_residual is None else window_residual,
                         mode, position_mode, evict_factory)
    tts_model._gistkv_installed = {"window": window, "mode": mode, "position_mode": position_mode,
                                   "window_residual": window_residual}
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
            c = layer.self_attn._region_cache
            # per position: k + v, each n_kv_heads * head_dim
            per_pos = 2 * c.sink_k.size(1) * c.sink_k.size(3) * dtype_bytes if c.sink_k is not None else 0
            total += per_pos * c.occupied
    return total
