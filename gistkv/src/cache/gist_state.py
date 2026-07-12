"""P2 decode-path gist: the incremental (O(1)/step) counterpart to the parallel
gist_attn.py used in training. Plugs into ThreeRegionCache's existing hooks —
`evict_callback` folds each evicted (rotated k, raw v) into a fixed-size state, and
`region_decode_step` calls `gist.blend(out, q_r)` to add the readout.

State per layer, per KV-head:  S = Σ γ^(t-j) φ(k_j) v_jᵀ  (d×d),  z = Σ γ^(t-j) φ(k_j) (d)
Readout for the rotated query q:  φ(q)ᵀ S / (φ(q)ᵀ z),  combined via a learned per-head gate.
φ = elu+1; keys/queries are RoPE-rotated (matches gist_attn.py, which rotates before φ).
γ=1 ⇒ plain accumulation (the trained config). Fixed size ⇒ per-stream KV is O(1) in duration.
"""
import torch
import torch.nn.functional as F


def _phi(x):
    return F.elu(x) + 1.0


class GistState:
    def __init__(self, gate: torch.Tensor, num_kv_heads: int, num_q_heads: int,
                 head_dim: int, gamma: float = 1.0, eps: float = 1e-6):
        self.gate = gate                 # [Hq, d]
        self.Hkv, self.Hq, self.d = num_kv_heads, num_q_heads, head_dim
        self.rep = num_q_heads // num_kv_heads
        self.gamma = gamma
        self.eps = eps
        self.S = None                    # [B, Hkv, d, d]
        self.z = None                    # [B, Hkv, d]
        self.gW = None                   # γ^W scaling for a newly-evicted key (set lazily)

    def reset(self):
        """Clear accumulated evicted-KV state between generations; KEEP the trained gate."""
        self.S = None
        self.z = None

    def fold(self, k_rot: torch.Tensor, v: torch.Tensor, window: int):
        """Fold one evicted position (RoPE-rotated key, raw value; [B,Hkv,1,d])."""
        kf = _phi(k_rot)                                   # [B,Hkv,1,d]
        outer = kf.transpose(-2, -1) @ v                   # [B,Hkv,d,d]
        knew = kf.squeeze(2)                               # [B,Hkv,d]
        if self.gamma != 1.0 and self.gW is None:
            self.gW = self.gamma ** window
        scale = 1.0 if self.gamma == 1.0 else self.gW
        if self.S is None:
            self.S = outer * scale
            self.z = knew * scale
        else:
            g = self.gamma
            self.S = (g * self.S) + outer * scale if g != 1.0 else self.S + outer
            self.z = (g * self.z) + knew * scale if g != 1.0 else self.z + knew

    def blend(self, out: torch.Tensor, q_r: torch.Tensor) -> torch.Tensor:
        """Add the gist readout to the window-attention output. out,q_r: [B,Hq,1,d]."""
        if self.S is None:                                 # nothing evicted yet
            return out
        qf = _phi(q_r)                                     # [B,Hq,1,d]
        Sx = self.S.repeat_interleave(self.rep, dim=1)     # [B,Hq,d,d]
        zx = self.z.repeat_interleave(self.rep, dim=1)     # [B,Hq,d]
        num = qf @ Sx                                      # [B,Hq,1,d]
        den = (qf * zx.unsqueeze(2)).sum(-1, keepdim=True).clamp(min=self.eps)  # [B,Hq,1,1]
        gist = num / den                                   # [B,Hq,1,d]
        return out + self.gate.view(1, self.Hq, 1, self.d) * gist
