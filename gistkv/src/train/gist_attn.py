"""P2 rung2 — the gist: fold evicted KV into a compact, query-readable state so the
deep-eviction conditioning gap (relMSE 0.14 at the tail, results/p2_findings.md) closes.

Student attention at audio position i = exact softmax over [sink + last-W window]
  PLUS a linear-attention readout over the EVICTED audio (positions in [sink_end, i-W]):
      gist_out_i = phi(q_i)^T S_i / (phi(q_i)^T z_i),   S_i = sum_evicted gamma^(i-j) phi(k_j) v_j^T
  combined:  out_i = window_softmax_out_i + gate ⊙ gist_out_i
`gate` is a learned per-head vector, init 0 → the student starts identical to the
training-free windowed baseline and learns how much of the evicted summary to read.

Parallel (teacher-forced) form for training/distillation; O(T^2) masked — fine at the
sequence lengths here. phi = elu+1 (positive feature map). The teacher path (full
attention, gist off) is unchanged. Toggle per module via `_gist_enabled`.
"""
import math
import types
import torch
import torch.nn as nn
import torch.nn.functional as F

from voxcpm.modules.minicpm4.model import apply_rotary_pos_emb


def _phi(x):
    return F.elu(x) + 1.0                      # positive feature map for linear attention


def _gist_attn_forward(self, hidden_states, position_emb, is_causal):
    """Attention with an optional evicted-KV gist. Modes (per-module flags):
       _gist_enabled=False, _train_mask=None  -> full causal (teacher, unchanged)
       _gist_enabled=False, _train_mask=M     -> exact sink+window (training-free student)
       _gist_enabled=True                     -> sink+window + gist readout (rung-2 student)
    """
    bsz, q_len, _ = hidden_states.size()
    H, Hkv, d = self.num_heads, self.num_key_value_heads, self.head_dim
    q = self.q_proj(hidden_states).view(bsz, q_len, H, d).transpose(1, 2)
    k = self.k_proj(hidden_states).view(bsz, q_len, Hkv, d).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, q_len, Hkv, d).transpose(1, 2)
    if position_emb is not None:
        cos, sin = position_emb
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()

    if not getattr(self, "_gist_enabled", False):
        m = getattr(self, "_train_mask", None)
        if m is not None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=m, enable_gqa=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)
        out = out.transpose(1, 2).contiguous().reshape(bsz, q_len, H * d)
        return self.o_proj(out), (k, v)

    # ---- gist student: exact window softmax + linear gist over evicted audio ----
    # GQA: expand kv heads to query heads
    rep = H // Hkv
    kx = k.repeat_interleave(rep, dim=1)       # [B,H,T,d]
    vx = v.repeat_interleave(rep, dim=1)
    win_mask = self._gist_win_mask             # [1,1,T,T] bool (sink+window, exact)
    out_win = F.scaled_dot_product_attention(q, kx, vx, attn_mask=win_mask)   # [B,H,T,d]

    # linear gist readout over the evicted-audio region
    qf, kf = _phi(q), _phi(kx)                                # [B,H,T,d]
    A = torch.einsum("bhid,bhjd->bhij", qf, kf)               # affinity [B,H,T,T]
    A = A * self._gist_decay_mask                             # gamma^(i-j) over evicted keys, else 0
    num = torch.einsum("bhij,bhjd->bhid", A, vx)              # [B,H,T,d]
    den = A.sum(-1, keepdim=True).clamp(min=1e-6)             # [B,H,T,1]
    gist = num / den                                         # [B,H,T,d]

    out = out_win + self.gist_gate.view(1, H, 1, d) * gist    # gate init 0 => == out_win
    out = out.transpose(1, 2).contiguous().reshape(bsz, q_len, H * d)
    return self.o_proj(out), (k, v)


def build_gist_masks(text_mask, window, gamma=1.0):
    """Precompute per-sequence masks. text_mask [B,L] (1 on sink/text).
    Returns (win_mask [B,1,L,L] bool sink+window, decay_mask [1,1,L,L] gamma^(i-j) over
    evicted audio keys only). B is assumed 1 for training (per-example)."""
    B, L = text_mask.shape
    dev = text_mask.device
    idx = torch.arange(L, device=dev)
    causal = idx.view(L, 1) >= idx.view(1, L)
    recent = idx.view(1, L) > (idx.view(L, 1) - window)
    sink = text_mask.bool().view(B, 1, L)
    win = (causal.view(1, L, L) & (recent.view(1, L, L) | sink)).unsqueeze(1)      # [B,1,L,L]
    audio = (~text_mask.bool())[0].view(1, L)                                      # [1,L] over keys
    evicted = causal & (idx.view(1, L) <= (idx.view(L, 1) - window)) & audio       # [L,L] key j evicted for i
    dist = (idx.view(L, 1) - idx.view(1, L)).clamp(min=0).float()
    decay = (gamma ** dist) * evicted.float()
    return win, decay.view(1, 1, L, L)


def install_gist_attn(*backbones, head_dim=None):
    """Patch attention to the gist-aware forward and attach a per-head gate (init 0,
    so the student == training-free windowed until trained)."""
    for lm in backbones:
        for layer in lm.layers:
            attn = layer.self_attn
            hd = head_dim or attn.head_dim
            if not hasattr(attn, "gist_gate"):
                attn.gist_gate = nn.Parameter(torch.zeros(attn.num_heads, hd, device=next(attn.parameters()).device))
            attn._gist_enabled = False
            attn._train_mask = None
            attn.forward = types.MethodType(_gist_attn_forward, attn)
    return backbones


def set_gist(enabled, win_mask=None, decay_mask=None, *backbones):
    for lm in backbones:
        for layer in lm.layers:
            a = layer.self_attn
            a._gist_enabled = enabled
            if enabled:
                a._gist_win_mask = win_mask
                a._gist_decay_mask = decay_mask
            a._train_mask = None


def gist_gate_params(*backbones):
    ps = []
    for lm in backbones:
        for layer in lm.layers:
            ps.append(layer.self_attn.gist_gate)
    return ps
