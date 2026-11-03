"""Tiny random-weight MiniCPM backbones built from the REAL vendored model code."""
import torch

from voxcpm.modules.minicpm4.config import MiniCPM4Config, RopeScalingConfig
from voxcpm.modules.minicpm4.model import MiniCPMModel


def tiny_config(no_rope=False, layers=2, hidden=64, heads=4, kv_heads=2):
    hd = hidden // heads
    return MiniCPM4Config(
        bos_token_id=1, eos_token_id=2, hidden_size=hidden, intermediate_size=2 * hidden,
        max_position_embeddings=4096, num_attention_heads=heads, num_hidden_layers=layers,
        num_key_value_heads=kv_heads, rms_norm_eps=1e-6,
        rope_scaling=RopeScalingConfig(type="longrope", long_factor=[1.0] * (hd // 2),
                                       short_factor=[1.0] * (hd // 2), original_max_position_embeddings=4096),
        vocab_size=0, use_mup=False, scale_emb=1.0, dim_model_base=hidden, scale_depth=1.0,
        rope_theta=10000.0, no_rope=no_rope)


def tiny_lm(no_rope=False, seed=0, **kw):
    torch.manual_seed(seed)
    lm = MiniCPMModel(tiny_config(no_rope=no_rope, **kw)).float().eval()
    for p in lm.parameters():          # larger weights -> attention patterns that actually differ
        p.data.normal_(0, 0.2) if p.dim() > 1 else None
    return lm


def run_backbone(lm, prefill, steps):
    """Prefill [1,P,H] then decode steps [N,1,H]; returns [N+1, 1, H] hiddens."""
    with torch.no_grad():
        enc, kv = lm.forward(inputs_embeds=prefill, is_causal=True)
        lm.kv_cache.fill_caches(kv)
        out = [enc[:, -1, :].clone()]
        for n in range(steps.size(0)):
            pos = torch.tensor([lm.kv_cache.step()])
            out.append(lm.forward_step(steps[n], pos).clone())
    return torch.stack(out)


def inputs(lm, P=12, N=40, seed=1):
    g = torch.Generator().manual_seed(seed)
    H = lm.config.hidden_size
    return torch.randn(1, P, H, generator=g), torch.randn(N, 1, H, generator=g)
