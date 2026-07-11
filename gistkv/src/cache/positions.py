"""RoPE re-indexing for the three-region cache (StreamingLLM-style).

VoxCPM's MiniCPM backbone applies RoPE to keys *before* they enter the cache,
using absolute positions. For a sliding-window cache we must instead assign each
retained key a position equal to its slot in the *compacted* cache (sink first,
then window), so relative distances stay bounded as generation grows.

To do this exactly (no accumulated re-rotation error) we store keys/queries
*pre-RoPE* and apply RoPE fresh each step at the assigned positions. This module
holds the single-tensor RoPE application used for that.
"""
import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_single(x: torch.Tensor, position_ids: torch.Tensor, rope_emb) -> torch.Tensor:
    """Apply RoPE to x at the given positions.

    Args:
        x: [B, H, T, d] pre-RoPE tensor (queries or keys).
        position_ids: [T] long tensor of positions to rotate each of the T slots to.
        rope_emb: a MiniCPMLongRoPE; rope_emb(position_ids) -> (cos, sin), each [T, d].
    Returns:
        [B, H, T, d] rotated tensor, same dtype as x.

    Mirrors voxcpm.modules.minicpm4.model.apply_rotary_pos_emb (fp32 rotate,
    cast back), so numerics match the backbone exactly when position_ids are the
    absolute positions.
    """
    cos, sin = rope_emb(position_ids)  # [T, d] each; broadcasts against [B,H,T,d]
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    cos = cos.to(torch.float32)
    sin = sin.to(torch.float32)
    out = xf * cos + rotate_half(xf) * sin
    return out.to(orig_dtype)
