"""P2 rung2 — the gist: fold evicted KV into a compact, query-readable state so the
deep-eviction conditioning gap (relMSE 0.14 at the tail, results/p2_findings.md) closes.

Student attention at audio position i = exact softmax over [sink + last-W window]
  PLUS a MULTI-TIMESCALE linear-attention readout over the EVICTED audio: for each decay
  rate γ_k in GAMMAS, gist_k = φ(q_i)ᵀ S_k / (φ(q_i)ᵀ z_k), S_k = Σ γ_k^(i-j) φ(k_j) v_jᵀ.
  combined:  out_i = window_out_i + Σ_k gate_k ⊙ gist_k
Multiple γ (e.g. 1.0, 0.98, 0.9) let the fixed-size state capture history at several depths
— more capacity, still O(1) and still a BOUNDED CORRECTION (gates init 0, no over-reliance).
GAMMAS defaults to [1.0] (the single-timescale design); set GISTKV_GAMMAS="1.0,0.98,0.9".
"""
import os
import types
import torch
import torch.nn as nn
import torch.nn.functional as F

from voxcpm.modules.minicpm4.model import apply_rotary_pos_emb

GAMMAS = [float(g) for g in os.environ.get("GISTKV_GAMMAS", "1.0").split(",")]


def _phi(x):
    return F.elu(x) + 1.0                      # positive feature map for linear attention


def _gist_attn_forward(self, hidden_states, position_emb, is_causal):
    """Attention with an optional multi-timescale evicted-KV gist."""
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

    # ---- gist student: exact window softmax + multi-timescale linear gist over evicted ----
    rep = H // Hkv
    kx = k.repeat_interleave(rep, dim=1)       # [B,H,T,d]
    vx = v.repeat_interleave(rep, dim=1)
    out_win = F.scaled_dot_product_attention(q, kx, vx, attn_mask=self._gist_win_mask)  # [B,H,T,d]

    qf, kf = _phi(q), _phi(kx)                                # [B,H,T,d]
    A = torch.einsum("bhid,bhjd->bhij", qf, kf)               # affinity [B,H,T,T]
    decays = self._gist_decay_mask                            # [K,1,T,T] (γ_k^(i-j) over evicted)
    gate = self.gist_gate                                     # [K,H,d]
    out = out_win
    for kk in range(decays.size(0)):
        Ak = A * decays[kk]                                   # [B,H,T,T]
        num = torch.einsum("bhij,bhjd->bhid", Ak, vx)         # [B,H,T,d]
        den = Ak.sum(-1, keepdim=True).clamp(min=1e-6)
        out = out + gate[kk].view(1, H, 1, d) * (num / den)
    out = out.transpose(1, 2).contiguous().reshape(bsz, q_len, H * d)
    return self.o_proj(out), (k, v)


def build_gist_masks(text_mask, window, gamma=None):
    """Returns (win_mask [B,1,L,L] bool, decays [K,1,L,L] with γ_k^(i-j) over evicted audio
    keys for each γ_k in GAMMAS). `gamma` is ignored (kept for signature compat)."""
    B, L = text_mask.shape
    dev = text_mask.device
    idx = torch.arange(L, device=dev)
    causal = idx.view(L, 1) >= idx.view(1, L)
    recent = idx.view(1, L) > (idx.view(L, 1) - window)
    sink = text_mask.bool().view(B, 1, L)
    win = (causal.view(1, L, L) & (recent.view(1, L, L) | sink)).unsqueeze(1)      # [B,1,L,L]
    audio = (~text_mask.bool())[0].view(1, L)
    evicted = (causal & (idx.view(1, L) <= (idx.view(L, 1) - window)) & audio).float()
    dist = (idx.view(L, 1) - idx.view(1, L)).clamp(min=0).float()
    decays = torch.stack([(g ** dist) * evicted for g in GAMMAS])                  # [K,L,L]
    return win, decays.view(len(GAMMAS), 1, L, L)


def install_gist_attn(*backbones, head_dim=None):
    """Patch attention + attach a [K,H,d] gate (init 0, K=len(GAMMAS))."""
    K = len(GAMMAS)
    for lm in backbones:
        for layer in lm.layers:
            attn = layer.self_attn
            hd = head_dim or attn.head_dim
            if not hasattr(attn, "gist_gate") or attn.gist_gate.shape[0] != K:
                attn.gist_gate = nn.Parameter(torch.zeros(K, attn.num_heads, hd, device=next(attn.parameters()).device))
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
    return [layer.self_attn.gist_gate for lm in backbones for layer in lm.layers]
