"""GistKV gist inside the paged server (VoxCPM2 / nanovllm), enabled by GISTKV_GIST_CKPT.

The bounded cache already frees middle KV blocks (BlockManager.evict_middle). With the
gist, every freed block is first FOLDED into a fixed-size per-sequence state, per
causal attention layer and KV head:

    S += Σ_t φ(k_t) v_tᵀ      z += Σ_t φ(k_t)        φ = elu + 1

and every decode step adds the trained, gated readout to the window attention:

    o += gate ⊙ φ(q)ᵀ S / (φ(q)ᵀ z)

This is the server twin of gistkv/src/cache/gist_state.py (same math; keys and queries
are post-RoPE in both). State lives in a slot pool [n_slots + 1, Hkv, d, d] (fp32);
slot n_slots is an all-zero dummy used by padded CUDA-graph rows and non-gist streams.

Ordering contract (why folding is safe): the scheduler frees blocks while it builds a
decode batch; the runner folds them in prepare_decode_context, BEFORE the model forward
writes any new KV. A freed block can only be overwritten by that forward, so the fold
always reads the evicted sequence's data.
"""
import os

import torch
import torch.nn.functional as F

ENV_CKPT = "GISTKV_GIST_CKPT"
ENV_SLOTS = "GISTKV_GIST_SLOTS"


def gist_enabled() -> bool:
    return bool(os.environ.get(ENV_CKPT))


def num_gist_slots(max_num_seqs: int) -> int:
    # Streams can outnumber max_num_seqs (decode round-robins over all running streams),
    # so the slot count is its own knob; admission waits when every slot is taken.
    return int(os.environ.get(ENV_SLOTS, 2 * max_num_seqs))


def phi(x: torch.Tensor) -> torch.Tensor:
    return F.elu(x) + 1.0


def fold_blocks(k_blocks: torch.Tensor, v_blocks: torch.Tensor):
    """[n, block, Hkv, d] post-RoPE keys / values -> (dS [n,Hkv,d,d], dz [n,Hkv,d]) in fp32."""
    kf = phi(k_blocks.float())
    return torch.einsum("nthd,nthe->nhde", kf, v_blocks.float()), kf.sum(1)


def gist_read(q: torch.Tensor, S: torch.Tensor, z: torch.Tensor, gate: torch.Tensor, eps: float = 1e-6):
    """q [B,Hq,d] post-RoPE; S [B,Hkv,d,d], z [B,Hkv,d] fp32; gate [Hq,d] -> gated readout [B,Hq,d]."""
    B, hq, d = q.shape
    hkv = S.shape[1]
    rep = hq // hkv
    qf = phi(q.float()).view(B, hkv, rep, d)              # query head h reads kv head h // rep
    num = torch.einsum("bgrd,bgde->bgre", qf, S)
    den = (qf * z.unsqueeze(2)).sum(-1, keepdim=True).clamp(min=eps)
    return (gate.float().view(1, hkv, rep, d) * num / den).reshape(B, hq, d).to(q.dtype)


class GistPool:
    """Per-slot gist state for a list of causal Attention layers (base_lm then residual_lm)."""

    def __init__(self, layers, gates, n_slots: int, device="cuda"):
        if len(layers) != len(gates):
            raise ValueError(f"{len(gates)} gates for {len(layers)} causal attention layers")
        self.n_slots = n_slots
        self.dummy = n_slots
        self.layers = list(layers)
        self.S, self.z, self.gate = [], [], []
        for i, (attn, g) in enumerate(zip(self.layers, gates)):
            if g.numel() != attn.num_heads * attn.head_dim:
                raise ValueError(f"layer {i}: gate {tuple(g.shape)} does not match {attn.num_heads}x{attn.head_dim}")
            self.S.append(torch.zeros(n_slots + 1, attn.num_kv_heads, attn.head_dim, attn.head_dim,
                                      dtype=torch.float32, device=device))
            self.z.append(torch.zeros(n_slots + 1, attn.num_kv_heads, attn.head_dim, dtype=torch.float32, device=device))
            self.gate.append(g.reshape(attn.num_heads, attn.head_dim).to(device))
            attn.gist, attn.gist_idx = self, i

    def bytes_per_slot(self) -> int:
        return sum(s[0].numel() * s.element_size() + z[0].numel() * z.element_size() for s, z in zip(self.S, self.z))

    def reset(self, slots):
        if not slots:
            return
        idx = torch.tensor(slots, dtype=torch.long, device=self.S[0].device)
        for S, z in zip(self.S, self.z):
            S.index_fill_(0, idx, 0.0)
            z.index_fill_(0, idx, 0.0)

    def fold(self, slots, block_ids):
        """Fold whole evicted blocks (block_ids[i] belongs to slots[i]) into every layer."""
        if not block_ids:
            return
        dev = self.S[0].device
        sl = torch.tensor(slots, dtype=torch.long, device=dev)
        bl = torch.tensor(block_ids, dtype=torch.long, device=dev)
        for attn, S, z in zip(self.layers, self.S, self.z):
            dS, dz = fold_blocks(attn.k_cache.index_select(0, bl), attn.v_cache.index_select(0, bl))
            S.index_add_(0, sl, dS)
            z.index_add_(0, sl, dz)

    def read(self, layer_idx: int, q: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        return gist_read(q, self.S[layer_idx].index_select(0, slots), self.z[layer_idx].index_select(0, slots),
                         self.gate[layer_idx])


def load_gates(path: str, window: int, block_size: int):
    """Gate list from a p5_v2_distill_gist.py checkpoint; refuses mismatched training geometry."""
    ck = torch.load(path, map_location="cpu")
    meta = ck.get("meta", {})
    if meta.get("mode", "linear") != "linear":
        raise ValueError("server gist supports the single-timescale linear gist only")
    for key, want in (("window", window), ("block_size", block_size)):
        if key in meta and meta[key] != want:   # an exact-window gist (block_size None) is a mismatch too
            raise ValueError(f"gist trained with {key}={meta[key]} but the server runs {key}={want}")
    return ck["gate"]
