"""Parallel (teacher-forced) sink+window attention for VoxCPM backbones — the
training-side counterpart to gistkv/src/model/hybrid_attn.py (which does the
step-by-step decode). For self-distillation we need ONE parallel forward over
the whole sequence under a sink+window mask, not the O(T) decode loop.

Mechanism: monkeypatch MiniCPMAttention.forward to consult a per-module
`_train_mask` (a boolean [B,1,L,L] additive mask). When set, SDPA uses it
instead of `is_causal`; when None, behaviour is byte-identical to the original
(is_causal). set_window_mask(...) installs the mask on every layer of both
backbones before the student forward; clear_window_mask() restores teacher mode.

The sink = the text prompt prefix (positions where text_mask==1), matching P1's
"pin the whole prompt" definition; the window = the last W audio patches.
"""
import types
import torch
import torch.nn.functional as F

from voxcpm.modules.minicpm4.model import apply_rotary_pos_emb


def build_sink_window_mask(text_mask: torch.Tensor, window: int) -> torch.Tensor:
    """Boolean attend-mask [B,1,L,L] (True = keep). Position i attends to j iff
    j<=i (causal) AND (text_mask[b,j] (sink) OR j > i-window (recent window)).
    `text_mask`: [B,L] with 1 on text/prompt positions, 0 on audio."""
    B, L = text_mask.shape
    dev = text_mask.device
    idx = torch.arange(L, device=dev)
    causal = idx.view(L, 1) >= idx.view(1, L)                      # [L,L] j<=i
    recent = idx.view(1, L) > (idx.view(L, 1) - window)            # [L,L] j> i-W
    sink = text_mask.bool().view(B, 1, L)                          # [B,1,L] over j
    keep = causal.view(1, L, L) & (recent.view(1, L, L) | sink)   # [B,L,L]
    return keep.unsqueeze(1)                                       # [B,1,L,L]


def _masked_attn_forward(self, hidden_states, position_emb, is_causal):
    """Drop-in for MiniCPMAttention.forward that honours self._train_mask."""
    bsz, q_len, _ = hidden_states.size()
    q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    if position_emb is not None:
        cos, sin = position_emb
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    m = getattr(self, "_train_mask", None)
    if m is not None:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=m, enable_gqa=True)
    else:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)
    out = out.transpose(1, 2).contiguous().reshape(bsz, q_len, self.num_heads * self.head_dim)
    return self.o_proj(out), (k, v)


def install_windowed_attn(*backbones):
    """Patch MiniCPMAttention.forward on every layer of the given backbones so it
    consults `_train_mask`. Idempotent; teacher behaviour unchanged until a mask
    is set."""
    for lm in backbones:
        for layer in lm.layers:
            attn = layer.self_attn
            attn._train_mask = None
            attn.forward = types.MethodType(_masked_attn_forward, attn)
    return backbones


def set_window_mask(mask, *backbones):
    for lm in backbones:
        for layer in lm.layers:
            layer.self_attn._train_mask = mask


def clear_window_mask(*backbones):
    set_window_mask(None, *backbones)


def conditioning_forward(model, text_tokens, text_mask, audio_feats, audio_mask):
    """Replicates VoxCPMModel.forward lines 302-325 up to `dit_hidden` (the DiT
    conditioning `mu` that feeds the diffusion head) — the distillation target.
    Skips the expensive diffusion head. The backbones honour any mask set via
    set_window_mask(); with no mask this is the exact teacher conditioning.
    Returns dit_hidden [B, T, D_dit]."""
    dtype = model._dtype()
    text_tokens = text_tokens.to(model.device, dtype=torch.long)
    text_mask = text_mask.to(model.device, dtype=dtype)
    audio_feats = audio_feats.to(model.device, dtype=dtype)
    audio_mask = audio_mask.to(model.device, dtype=dtype)

    feat_embed = model.enc_to_lm_proj(model.feat_encoder(audio_feats))
    scale_emb = getattr(model.config.lm_config, "scale_emb", 1.0)
    if not getattr(model.config.lm_config, "use_mup", False):
        scale_emb = 1.0
    text_embed = model.base_lm.embed_tokens(text_tokens) * scale_emb
    combined = text_mask.unsqueeze(-1) * text_embed + audio_mask.unsqueeze(-1) * feat_embed

    enc_outputs, _ = model.base_lm(inputs_embeds=combined, is_causal=True)
    enc_outputs = enc_outputs.to(dtype)
    enc_outputs = model.fsq_layer(enc_outputs) * audio_mask.unsqueeze(-1) + enc_outputs * text_mask.unsqueeze(-1)
    lm_hidden = torch.cat((torch.zeros_like(enc_outputs[:, 0:1, :]), enc_outputs[:, :-1, :]), dim=1)

    residual_inputs = enc_outputs + audio_mask.unsqueeze(-1) * feat_embed
    residual_outputs, _ = model.residual_lm(inputs_embeds=residual_inputs, is_causal=True)
    residual_outputs = residual_outputs.to(dtype)
    residual_hidden = torch.cat((torch.zeros_like(residual_outputs[:, 0:1, :]), residual_outputs[:, :-1, :]), dim=1)

    return model.lm_to_dit_proj(lm_hidden) + model.res_to_dit_proj(residual_hidden)


def conditioning_forward_v2(model, text_tokens, text_mask, audio_feats, audio_mask):
    """VoxCPM2 counterpart of conditioning_forward: replicates VoxCPM2Model.forward up to
    `dit_hidden` ([B, T, 2*h_dit]). v2 differs from v1 in two places: the residual LM
    input is fusion_concat_proj([enc_out, feat_embed]) and the two DiT projections are
    CONCATENATED, not summed. Verified against model.forward by
    gistkv/tests/gpu/test_v2_gist_gpu.py::test_conditioning_forward_v2_matches_model."""
    dtype = model._dtype()
    text_tokens = text_tokens.to(model.device, dtype=torch.long)
    text_mask = text_mask.to(model.device, dtype=dtype)
    audio_feats = audio_feats.to(model.device, dtype=dtype)
    audio_mask = audio_mask.to(model.device, dtype=dtype)

    feat_embed = model.enc_to_lm_proj(model.feat_encoder(audio_feats))
    scale_emb = getattr(model.config.lm_config, "scale_emb", 1.0)
    if not getattr(model.config.lm_config, "use_mup", False):
        scale_emb = 1.0
    text_embed = model.base_lm.embed_tokens(text_tokens) * scale_emb
    combined = text_mask.unsqueeze(-1) * text_embed + audio_mask.unsqueeze(-1) * feat_embed

    enc_outputs, _ = model.base_lm(inputs_embeds=combined, is_causal=True)
    enc_outputs = enc_outputs.to(dtype)
    enc_outputs = model.fsq_layer(enc_outputs) * audio_mask.unsqueeze(-1) + enc_outputs * text_mask.unsqueeze(-1)
    lm_hidden = torch.cat((torch.zeros_like(enc_outputs[:, 0:1, :]), enc_outputs[:, :-1, :]), dim=1)

    residual_inputs = model.fusion_concat_proj(torch.cat((enc_outputs, audio_mask.unsqueeze(-1) * feat_embed), dim=-1))
    residual_outputs, _ = model.residual_lm(inputs_embeds=residual_inputs, is_causal=True)
    residual_outputs = residual_outputs.to(dtype)
    residual_hidden = torch.cat((torch.zeros_like(residual_outputs[:, 0:1, :]), residual_outputs[:, :-1, :]), dim=1)

    return torch.cat((model.lm_to_dit_proj(lm_hidden), model.res_to_dit_proj(residual_hidden)), dim=-1)


def conditioning_forward_auto(model, *args):
    """v2 models have fusion_concat_proj; v1 models do not."""
    fn = conditioning_forward_v2 if hasattr(model, "fusion_concat_proj") else conditioning_forward
    return fn(model, *args)
