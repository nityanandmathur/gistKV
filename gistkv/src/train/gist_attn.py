"""P2 rung2 — the gist: fold evicted KV into a compact, query-readable state so the
deep-eviction conditioning gap closes. Two read mechanisms (GISTKV_MODE):

- "linear" (default): multi-timescale linear-attention state S_k = Σ γ_k^(i-j) φ(k)vᵀ,
  read via φ(q)ᵀS_k. Cheap and O(1) but φ=elu+1 is a lossy softmax approximation → plateaus.
- "landmark": N learned per-head pooling queries P softmax-pool the evicted KV into N
  landmark (key,value) pairs (actual content, softmax-pooled — faithful); the current query
  reads the N landmarks via EXACT softmax. Fixed N → O(1); more faithful than linear.

Both combine with the exact window via a per-head gate initialized to 0 → the student starts
identical to the windowed baseline and learns the gist as a BOUNDED CORRECTION (no over-reliance).
Env: GISTKV_MODE=linear|landmark, GISTKV_GAMMAS="1.0,0.98,0.9" (linear), GISTKV_NLAND=8 (landmark).
"""
import os
import types
import torch
import torch.nn as nn
import torch.nn.functional as F

from voxcpm.modules.minicpm4.model import apply_rotary_pos_emb

MODE = os.environ.get("GISTKV_MODE", "linear")
GAMMAS = [float(g) for g in os.environ.get("GISTKV_GAMMAS", "1.0").split(",")]
NLAND = int(os.environ.get("GISTKV_NLAND", "8"))


def _phi(x):
    return F.elu(x) + 1.0


def _gist_attn_forward(self, hidden_states, position_emb, is_causal):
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

    rep = H // Hkv
    kx = k.repeat_interleave(rep, dim=1)       # [B,H,T,d]
    vx = v.repeat_interleave(rep, dim=1)
    out_win = F.scaled_dot_product_attention(q, kx, vx, attn_mask=self._gist_win_mask)  # [B,H,T,d]
    T = q_len

    if MODE == "landmark":
        # N learned pooling queries softmax-pool the evicted KV into N landmark (k,v) pairs
        # PER POSITION, computed as N causal attentions via memory-efficient SDPA (no [T,T]).
        ev = self._gist_decay_mask.bool()                        # [1,1,T,T] key j evicted for query i
        P = self.land_P                                          # [H,N,d]
        # landmark queries tiled over positions -> [B, H*N, T, d]; keys/values repeated per landmark
        Ql = P.reshape(1, H * NLAND, 1, d).expand(bsz, H * NLAND, T, d)
        Kr = kx.repeat_interleave(NLAND, dim=1)                  # [B,H*N,T,d]
        Vr = vx.repeat_interleave(NLAND, dim=1)
        # broadcastable [1,1,T,T] mask -> SDPA mem-efficient backend (no O(T^2) materialization)
        Lv = F.scaled_dot_product_attention(Ql, Kr, Vr, attn_mask=ev)   # [B,H*N,T,d] pooled values
        Lk = F.scaled_dot_product_attention(Ql, Kr, Kr, attn_mask=ev)   # pooled keys
        Lv = torch.nan_to_num(Lv, 0.0).view(bsz, H, NLAND, T, d)       # early rows (no evicted) -> 0
        Lk = torch.nan_to_num(Lk, 0.0).view(bsz, H, NLAND, T, d)
        ql = torch.einsum("bhid,bhnid->bhin", q, Lk) / (d ** 0.5)      # [B,H,T,N] query reads landmarks
        w = ql.softmax(-1)
        gout = torch.einsum("bhin,bhnid->bhid", w, Lv)                # [B,H,T,d]
        gout = gout * ev.any(-1).view(1, 1, T, 1).float()             # zero where nothing evicted yet
        out = out_win + self.gist_gate.view(1, H, 1, d) * gout
    else:
        qf, kf = _phi(q), _phi(kx)
        A = torch.einsum("bhid,bhjd->bhij", qf, kf)
        decays = self._gist_decay_mask                           # [K,1,T,T]
        gate = self.gist_gate                                    # [K,H,d]
        out = out_win
        for kk in range(decays.size(0)):
            Ak = A * decays[kk]
            num = torch.einsum("bhij,bhjd->bhid", Ak, vx)
            den = Ak.sum(-1, keepdim=True).clamp(min=1e-6)
            out = out + gate[kk].view(1, H, 1, d) * (num / den)
    out = out.transpose(1, 2).contiguous().reshape(bsz, q_len, H * d)
    return self.o_proj(out), (k, v)


def build_gist_masks(text_mask, window, gamma=None):
    """win_mask [B,1,L,L]; and either (linear) decays [K,1,L,L] = γ_k^(i-j) over evicted,
    or (landmark) the evicted bool mask [1,1,L,L]."""
    B, L = text_mask.shape
    dev = text_mask.device
    idx = torch.arange(L, device=dev)
    causal = idx.view(L, 1) >= idx.view(1, L)
    recent = idx.view(1, L) > (idx.view(L, 1) - window)
    sink = text_mask.bool().view(B, 1, L)
    win = (causal.view(1, L, L) & (recent.view(1, L, L) | sink)).unsqueeze(1)
    audio = (~text_mask.bool())[0].view(1, L)
    ev = (causal & (idx.view(1, L) <= (idx.view(L, 1) - window)) & audio)          # [L,L] bool
    return _finish_masks(win, ev, idx, L)


def build_block_gist_masks(text_mask, window, block_size):
    """Block-granular masks matching the nanovllm server (BlockManager.evict_middle):
    the sink is the prompt rounded UP to a block (generated tokens sharing the last
    prompt block are pinned), and query i keeps the ceil(window/block_size) most recent
    blocks including its own. Same outputs as build_gist_masks. Assumes one prompt
    layout for the batch (B=1 in training)."""
    B, L = text_mask.shape
    dev = text_mask.device
    idx = torch.arange(L, device=dev)
    tm = text_mask[0].bool()
    S = int((~tm).nonzero()[0]) if (~tm).any() else L          # prompt length = first audio position
    sink_end = -(-S // block_size) * block_size
    wb = -(-window // block_size)
    causal = idx.view(L, 1) >= idx.view(1, L)
    keep = causal & ((idx.view(1, L) < sink_end) | (idx.view(1, L) // block_size > idx.view(L, 1) // block_size - wb))
    win = keep.view(1, 1, L, L).expand(B, 1, L, L)
    ev = causal & ~keep & (~tm).view(1, L)
    return _finish_masks(win, ev, idx, L)


def _finish_masks(win, ev, idx, L):
    if MODE == "landmark":
        return win, ev.view(1, 1, L, L)
    dist = (idx.view(L, 1) - idx.view(1, L)).clamp(min=0).float()
    decays = torch.stack([(g ** dist) * ev.float() for g in GAMMAS])
    return win, decays.view(len(GAMMAS), 1, L, L)


def install_gist_attn(*backbones, head_dim=None):
    K = len(GAMMAS)
    for lm in backbones:
        for layer in lm.layers:
            attn = layer.self_attn
            hd = head_dim or attn.head_dim
            dev = next(attn.parameters()).device
            if MODE == "landmark":
                if not hasattr(attn, "land_P"):
                    attn.land_P = nn.Parameter(0.02 * torch.randn(attn.num_heads, NLAND, hd, device=dev))
                    attn.gist_gate = nn.Parameter(torch.zeros(attn.num_heads, hd, device=dev))
            else:
                if not hasattr(attn, "gist_gate") or attn.gist_gate.dim() != 3 or attn.gist_gate.shape[0] != K:
                    attn.gist_gate = nn.Parameter(torch.zeros(K, attn.num_heads, hd, device=dev))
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
            attn = layer.self_attn
            ps.append(attn.gist_gate)
            if MODE == "landmark":
                ps.append(attn.land_P)
    return ps
