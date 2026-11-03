"""Score-based KV eviction baselines (H2O / TOVA), same memory budget as a window.

The sink is pinned exactly as in ThreeRegionCache. Instead of keeping the most RECENT
`budget` audio positions, each KV head keeps the `budget` audio positions with the
highest attention score:

  h2o  : accumulated attention mass since the token entered (Zhang et al., 2023);
         the most recent `recent` tokens are always kept (default budget // 2).
  tova : attention mass at the current step only (Oren et al., 2024), here per KV
         head (the paper averages heads; per-head keeps the GQA layout simple).

Scores are the attention probabilities of the KV group's query heads, summed. Keys are
stored RoPE-rotated at their true positions (absolute mode), so any subset is valid.
Memory per layer = sink + budget positions -> directly comparable to a W=budget window.
Score bookkeeping ([B, Hkv, budget] floats) is not counted as KV.
"""
import math

import torch

from .positions import apply_rope_single
from .kv_quant import bytes_per_value


class ScoredCache:
    mode = "scored"
    position_mode = "absolute"

    def __init__(self, budget: int, policy: str = "h2o", recent: int = None):
        if policy not in ("h2o", "tova"):
            raise ValueError(f"unknown policy {policy!r}")
        if budget < 1:
            raise ValueError("budget must be >= 1")
        self.budget = budget
        self.policy = policy
        self.recent = (budget // 2 if recent is None else recent) if policy == "h2o" else 0
        if self.recent >= budget:
            raise ValueError("recent must be < budget")
        self.gist = None
        self.evict_callback = None
        self.kv_quant = "none"
        self.reset()

    def reset(self):
        self.sink_k = self.sink_v = None
        self._sink_rope_k = None
        self.k = self.v = None          # [B,Hkv,n,d] rotated keys / raw values
        self.pos = None                 # [B,Hkv,n] absolute positions (diagnostics/tests)
        self.score = None               # [B,Hkv,n]
        self.n_seen = 0
        self.n_evicted = 0

    @property
    def S(self):
        return 0 if self.sink_k is None else self.sink_k.size(2)

    @property
    def win_len(self):
        return 0 if self.k is None else self.k.size(2)

    @property
    def occupied(self):
        return self.S + self.win_len

    def occupied_bytes(self, dtype_bytes: int = 2) -> int:
        if self.sink_k is None:
            return 0
        hkv, d = self.sink_k.size(1), self.sink_k.size(3)
        return int(2 * d * bytes_per_value("none", d, dtype_bytes=dtype_bytes) * hkv * self.occupied)

    def set_sink(self, k, v):
        self.sink_k, self.sink_v = k.detach(), v.detach()
        self._sink_rope_k = None


def scored_decode_step(cache: ScoredCache, q, k, v, rope_emb):
    """One decode step on PRE-RoPE q,k,v ([B,H,1,d]); returns [B,Hq,1,d]."""
    S = cache.S
    pos = S + cache.n_seen
    if rope_emb is not None:
        if cache._sink_rope_k is None:
            cache._sink_rope_k = apply_rope_single(cache.sink_k, torch.arange(S, device=q.device), rope_emb)
        pos_t = torch.tensor([pos], device=q.device)
        k_r, q_r, sink_keys = apply_rope_single(k, pos_t, rope_emb), apply_rope_single(q, pos_t, rope_emb), cache._sink_rope_k
    else:
        k_r, q_r, sink_keys = k, q, cache.sink_k
    B, hkv = k.size(0), k.size(1)
    new_pos = torch.full((B, hkv, 1), pos, device=q.device, dtype=torch.long)
    zero = torch.zeros(B, hkv, 1, device=q.device)
    if cache.k is None:
        cache.k, cache.v, cache.pos, cache.score = k_r, v, new_pos, zero
    else:
        cache.k = torch.cat([cache.k, k_r], 2)
        cache.v = torch.cat([cache.v, v], 2)
        cache.pos = torch.cat([cache.pos, new_pos], 2)
        cache.score = torch.cat([cache.score, zero], 2)
    cache.n_seen += 1

    keys = torch.cat([sink_keys, cache.k], 2).float()
    vals = torch.cat([cache.sink_v, cache.v], 2).float()
    hq, d = q_r.size(1), q_r.size(-1)
    rep = hq // hkv
    qg = q_r.float().view(B, hkv, rep, d)                       # query head i -> kv head i // rep
    p = (torch.einsum("bgrd,bgnd->bgrn", qg, keys) / math.sqrt(d)).softmax(-1)
    out = torch.einsum("bgrn,bgnd->bgrd", p, vals).reshape(B, hq, 1, d).to(q.dtype)

    mass = p[..., S:].sum(2)                                    # [B,Hkv,n] on audio keys
    cache.score = cache.score + mass if cache.policy == "h2o" else mass
    n = cache.k.size(2)
    if n > cache.budget:
        cand = cache.score.clone()
        if cache.recent:
            cand[..., n - cache.recent:] = float("inf")          # H2O: recent tokens are kept
        drop = cand.argmin(-1, keepdim=True)                     # [B,Hkv,1]
        keep = torch.ones_like(cache.score, dtype=torch.bool).scatter_(-1, drop, False)

        def g(t):
            return t[keep].view(B, hkv, n - 1, *t.shape[3:])
        cache.k, cache.v, cache.pos, cache.score = g(cache.k), g(cache.v), g(cache.pos), g(cache.score)
        cache.n_evicted += 1
    return out
