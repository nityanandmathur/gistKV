"""Which attention heads need long history? (DuoAttention-style probe, training-free.)

Under FULL attention on a teacher-forced long sequence, measure for every
(layer, KV head) the share of attention mass that audio queries put on keys a
sink+window cache would EVICT. Heads with high evicted mass need a long window
(or the gist); heads with ~0 can run a short window at no cost. allocate_head_windows
turns the scores into per-head windows that meet an average-window memory budget.

`evicted_attention_mass` is pure math (CPU-testable). `probe_backbone` patches a
MiniCPM backbone's attention forward to score each layer during one forward pass.
"""
import types
from contextlib import contextmanager

import torch

from voxcpm.modules.minicpm4.model import apply_rotary_pos_emb


def evicted_mask(text_mask: torch.Tensor, window: int) -> torch.Tensor:
    """[L, L] bool: key j is evicted for query i (causal, audio, older than the window)."""
    L = text_mask.numel()
    idx = torch.arange(L, device=text_mask.device)
    audio = ~text_mask.bool().view(1, L)
    return (idx.view(1, L) <= idx.view(L, 1) - window) & audio


def evicted_attention_mass(q, k, text_mask, window, chunk=256):
    """Mean (over queries that have evicted keys) attention mass on evicted keys.

    q: [Hq, L, d] rotated queries; k: [Hkv, L, d] rotated keys; text_mask: [L].
    Returns [Hkv] (query heads of one KV group are averaged)."""
    Hq, L, d = q.shape
    Hkv = k.shape[0]
    rep = Hq // Hkv
    kx = k.repeat_interleave(rep, dim=0).float()
    ev_all = evicted_mask(text_mask, window)
    tot = torch.zeros(Hq)
    cnt = 0
    idx = torch.arange(L, device=q.device)
    for s in range(0, L, chunk):
        e = min(L, s + chunk)
        ev = ev_all[s:e]                                          # [c, L]
        has = ev.any(-1)
        if not has.any():
            continue
        logits = torch.einsum("hid,hjd->hij", q[:, s:e].float(), kx) / d ** 0.5
        causal = idx.view(1, L) <= idx[s:e].view(-1, 1)
        p = logits.masked_fill(~causal, float("-inf")).softmax(-1)
        mass = (p * ev.unsqueeze(0)).sum(-1)                      # [Hq, c]
        tot += mass[:, has].sum(-1).cpu()
        cnt += int(has.sum())
    if cnt == 0:
        raise ValueError("No query has evicted keys; sequence shorter than the window?")
    return (tot / cnt).view(Hkv, rep).mean(-1)


def allocate_head_windows(scores, avg_window, w_small, w_large):
    """scores: {(lm, layer): [Hkv] mass}. Give w_large to the highest-mass heads and
    w_small to the rest so that the mean window over all heads <= avg_window.

    Returns {lm: [[w per kv head] per layer]} (layers in index order)."""
    if not w_small <= avg_window <= w_large:
        raise ValueError("need w_small <= avg_window <= w_large")
    flat = [(float(m), lm, layer, h) for (lm, layer), ms in scores.items() for h, m in enumerate(ms)]
    frac = (avg_window - w_small) / (w_large - w_small) if w_large > w_small else 0.0
    n_large = int(frac * len(flat))
    big = {(lm, layer, h) for _, lm, layer, h in sorted(flat, reverse=True)[:n_large]}
    out = {}
    for (lm, layer), ms in sorted(scores.items()):
        out.setdefault(lm, [])
        assert layer == len(out[lm]), "layers must be contiguous from 0"
        out[lm].append([w_large if (lm, layer, h) in big else w_small for h in range(len(ms))])
    return out


def _probe_forward(self, hidden_states, position_emb, is_causal):
    bsz, q_len, _ = hidden_states.size()
    q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    if position_emb is not None:
        cos, sin = position_emb
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    with torch.no_grad():
        self._probe_out.append(evicted_attention_mass(q[0], k[0], self._probe_text_mask, self._probe_window))
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)
    out = out.transpose(1, 2).contiguous().reshape(bsz, q_len, self.num_heads * self.head_dim)
    return self.o_proj(out), (k, v)


@contextmanager
def probe_backbone(lm, text_mask, window):
    """Within the context, each forward of `lm` appends a [Hkv] score per layer to
    layer.self_attn._probe_out. Restores the original forward on exit."""
    saved = []
    for layer in lm.layers:
        a = layer.self_attn
        saved.append(a.forward)
        a._probe_out, a._probe_text_mask, a._probe_window = [], text_mask, window
        a.forward = types.MethodType(_probe_forward, a)
    try:
        yield
    finally:
        for layer, fwd in zip(lm.layers, saved):
            layer.self_attn.forward = fwd
