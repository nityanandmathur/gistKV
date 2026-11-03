"""KV-cache quantization baseline (fake-quant: quantize -> dequantize at store time).

Reviewers will ask "why not just quantize the KV?". Quantization is orthogonal to
bounding it (it shrinks bytes per position; windowing/gist bound the number of
positions), so the honest comparison reports both alone and combined.

Stored values are quantized ONCE when they enter the cache and every later read sees
the dequantized value, which is what a real quantized cache returns. Keys are
quantized pre-RoPE (the bounded cache stores pre-RoPE keys and rotates on use);
rotation is orthogonal per frequency pair, so the error magnitude is unchanged.

Schemes (symmetric, absmax-scaled, per token and per KV head):
  fp8  : float8 e4m3, one scale per (token, head)          -> 1 B + scale/head_dim
  int8 : groups of `group` channels along head_dim          -> 1 B + scale/group
  int4 : same grouping, 15 levels [-7, 7]                    -> 0.5 B + scale/group
Scales are counted as 2 bytes (bf16) in `bytes_per_value`.
"""
import torch

MODES = ("none", "fp8", "int8", "int4")
_FP8_MAX = 448.0   # largest finite float8_e4m3fn


def fake_quant(x: torch.Tensor, mode: str = "none", group: int = 32) -> torch.Tensor:
    if mode == "none":
        return x
    if mode not in MODES:
        raise ValueError(f"unknown kv_quant mode {mode!r}; expected one of {MODES}")
    orig = x.dtype
    xf = x.float()
    if mode == "fp8":
        scale = xf.abs().amax(-1, keepdim=True).clamp(min=1e-8) / _FP8_MAX
        return ((xf / scale).to(torch.float8_e4m3fn).float() * scale).to(orig)
    d = xf.shape[-1]
    if d % group:
        raise ValueError(f"head_dim {d} not divisible by quant group {group}")
    qmax = 127.0 if mode == "int8" else 7.0
    g = xf.reshape(*xf.shape[:-1], d // group, group)
    scale = g.abs().amax(-1, keepdim=True).clamp(min=1e-8) / qmax
    q = (g / scale).round().clamp(-qmax, qmax) * scale
    return q.reshape(xf.shape).to(orig)


def bytes_per_value(mode: str, head_dim: int, group: int = 32, dtype_bytes: int = 2,
                    scale_bytes: int = 2) -> float:
    """Average stored bytes per K or V element, including scales."""
    if mode == "none":
        return float(dtype_bytes)
    if mode == "fp8":
        return 1.0 + scale_bytes / head_dim
    if mode == "int8":
        return 1.0 + scale_bytes / group
    if mode == "int4":
        return 0.5 + scale_bytes / group
    raise ValueError(f"unknown kv_quant mode {mode!r}")
