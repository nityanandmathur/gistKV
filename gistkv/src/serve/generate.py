"""GistKVModel — one inference object for every arm.

arm="full"         : stock VoxCPM (unbounded StaticKVCache) — the baseline.
arm="sink_window"  : P1 three-region cache, window W (training-free).
arm="gist"         : P2 (sink+window+gist); requires gist_state attached.
arm="scored"       : P5 baseline, H2O/TOVA score-based eviction at budget=window.

P5 cache options (sink_window / gist): block_size (server-matching block eviction),
kv_quant (+quant_group), head_windows (JSON path or dict from p5_head_probe.py),
text_evict_lookback (+text_probe_layer). Gist checkpoints may be gate-only (no LoRA).

All arms share generation defaults from configs/p0_baseline.yaml so nothing but
the cache differs (global engineering rule #1). Voice cloning uses VoxCPM v1's
prompt path (prompt_wav + prompt_text).
"""
import json

import numpy as np
import torch
from voxcpm import VoxCPM

from ..model.hybrid_attn import install_on_voxcpm, reset_on_voxcpm, cache_occupancy_bytes
from ..cache.text_evict import TextEvictTracker

BYTES_PER_PATCH = 15360  # both backbones, bf16 (results/p0_audit.md)


class GistKVModel:
    def __init__(
        self,
        hf_id="openbmb/VoxCPM-0.5B",
        device="cuda",
        arm="full",
        window=512,
        window_residual=None,
        position_mode="compact",
        optimize=False,
        max_length=6144,   # preallocated stock cache size for long (5-min) baseline
        lora_path=None,    # P2: load a trained windowed-adaptation LoRA on the backbones
        lora_r=16,
        lora_alpha=32,
        gist_ckpt=None,    # P2 rung2: {"lora":..., "gate":[...]} — enables the gist arm
        block_size=None,           # P5: server-matching block eviction
        kv_quant="none",           # P5: "fp8" | "int8" | "int4"
        quant_group=32,
        head_windows=None,         # P5: JSON path or {"base_lm": [[...]], "residual_lm": [[...]]}
        scored_policy="h2o",       # P5: arm="scored"
        scored_recent=None,
        text_evict_lookback=None,  # P5: drop spoken text more than N tokens behind
        text_probe_layer=None,
        allow_meta_mismatch=False,
        compile_head=False,        # P5: torch.compile ONLY the diffusion head + local encoder (no KV)
    ):
        ck = torch.load(gist_ckpt, map_location="cpu") if gist_ckpt is not None else None
        lora_config = None
        if lora_path is not None or (ck is not None and ck.get("lora")):
            if "VoxCPM2" in hf_id:
                from voxcpm.model.voxcpm2 import LoRAConfig
            else:
                from voxcpm.model.voxcpm import LoRAConfig
            lora_config = LoRAConfig(enable_lm=True, enable_dit=False, enable_proj=False,
                                     target_modules_lm=["q_proj", "k_proj", "v_proj", "o_proj"],
                                     r=lora_r, alpha=lora_alpha, dropout=0.0)
        self.vox = VoxCPM.from_pretrained(hf_id, load_denoiser=False, optimize=optimize,
                                          device=device, lora_config=lora_config)
        self.tts = self.vox.tts_model
        self.device = device
        self.arm = arm
        self.window = window
        self.position_mode = position_mode
        self._dtype = next(self.tts.base_lm.parameters()).dtype

        if arm == "full":
            # bump preallocated caches so a full 5-min baseline fits (prompt + gen).
            if max_length is not None:
                self.tts.base_lm.setup_cache(1, max_length, device, self._dtype)
                self.tts.residual_lm.setup_cache(1, max_length, device, self._dtype)
        elif arm in ("sink_window", "gist", "scored"):
            kw = {}
            if arm == "scored":
                kw.update(policy=scored_policy, recent=scored_recent)
            if block_size is not None:
                kw["block_size"] = block_size
            if kv_quant != "none":
                kw.update(kv_quant=kv_quant, quant_group=quant_group)
            if isinstance(head_windows, str):
                head_windows = json.load(open(head_windows))["head_windows"]
            if text_evict_lookback is not None:
                self.text_tracker = kw["text_evict"] = TextEvictTracker(text_evict_lookback)
                self._hook_ref_prefix()
            install_on_voxcpm(self.tts, window=window, mode=arm, position_mode=position_mode,
                              window_residual=window_residual, head_windows=head_windows,
                              text_probe_layer=text_probe_layer, **kw)
        else:
            raise ValueError(f"unknown arm {arm}")

        if lora_path is not None:
            sd = torch.load(lora_path, map_location=device)
            sd = {k: v.to(self._dtype) for k, v in sd.items()}
            missing, unexpected = self.tts.load_state_dict(sd, strict=False)
            assert not unexpected, f"unexpected LoRA keys: {unexpected[:3]}"
            assert any("lora_" in k for k in sd), "no lora_ keys in checkpoint"
            self.tts.set_lora_enabled(True)

        if gist_ckpt is not None:
            from ..model.hybrid_attn import attach_gist_on_voxcpm
            meta = ck.get("meta", {})
            if meta.get("mode", "linear") != "linear" or ck["gate"][0].dim() == 3 and ck["gate"][0].shape[0] != 1:
                raise ValueError("decode supports the single-timescale linear gist only; landmark / multi-gamma "
                                 "checkpoints are teacher-forced ablations")
            want = {"window": window, "block_size": block_size}
            bad = {k: (meta[k], v) for k, v in want.items() if k in meta and meta[k] != v}
            if bad and not allow_meta_mismatch:
                raise ValueError(f"gist checkpoint trained with {bad} (ckpt, requested); "
                                 "pass allow_meta_mismatch=True for a deliberate ablation")
            sd = ck.get("model") or ck.get("lora") or {}   # full-ft, LoRA, or gate-only checkpoint
            if sd:
                sd = {k: v.to(device, self._dtype) for k, v in sd.items()}
                self.tts.load_state_dict(sd, strict=False)
            if ck.get("lora"):
                self.tts.set_lora_enabled(True)
            attach_gist_on_voxcpm(self.tts, ck["gate"], window, gamma=1.0)

        if compile_head:
            # VoxCPM2.optimize() also fullgraph-compiles the backbones' forward_step, which
            # cannot trace the (dynamically growing) bounded cache. The per-patch diffusion
            # head and local encoder read no KV, so compiling just them is cache-agnostic.
            self.tts._feat_encoder_raw = self.tts.feat_encoder
            self.tts.feat_encoder = torch.compile(self.tts.feat_encoder, mode="reduce-overhead", fullgraph=True)
            self.tts.feat_decoder.estimator = torch.compile(self.tts.feat_decoder.estimator,
                                                            mode="reduce-overhead", fullgraph=True)

    # -- generation ----------------------------------------------------------
    def _hook_ref_prefix(self):
        """Text eviction must never drop the voice-cloning reference prefix: record its
        length (v2 _make_ref_prefix) as the tracker's protected head."""
        orig = getattr(self.tts, "_make_ref_prefix", None)
        if orig is None:
            return
        tracker = self.text_tracker

        def hooked(ref_feat, device):
            out = orig(ref_feat, device)
            tracker.protect_head = int(out[0].numel())
            return out
        self.tts._make_ref_prefix = hooked

    def _reset(self, seed=None):
        if self.arm in ("sink_window", "gist", "scored"):
            reset_on_voxcpm(self.tts)
        if getattr(self, "text_tracker", None) is not None:
            self.text_tracker.reset()
        if seed is not None:
            torch.manual_seed(int(seed) % (2**31 - 1))

    def generate(self, text, prompt_wav=None, prompt_text=None, cfg_value=2.0,
                 inference_timesteps=10, min_len=2, max_len=4096, seed=None, reference_wav=None):
        self._reset(seed)
        extra = {} if reference_wav is None else {"reference_wav_path": reference_wav}  # v2 voice cloning
        return self.vox.generate(
            text=text, prompt_wav_path=prompt_wav, prompt_text=prompt_text,
            cfg_value=cfg_value, inference_timesteps=inference_timesteps,
            min_len=min_len, max_len=max_len, retry_badcase=False, **extra,
        )

    def generate_streaming(self, text, prompt_wav=None, prompt_text=None, cfg_value=2.0,
                           inference_timesteps=10, min_len=2, max_len=4096, seed=None):
        self._reset(seed)
        return self.vox.generate_streaming(
            text=text, prompt_wav_path=prompt_wav, prompt_text=prompt_text,
            cfg_value=cfg_value, inference_timesteps=inference_timesteps,
            min_len=min_len, max_len=max_len,
        )

    # -- introspection -------------------------------------------------------
    def occupied_patches(self) -> int:
        if self.arm == "full":
            return int(self.tts.base_lm.kv_cache.current_length)
        return int(self.tts.base_lm.layers[0].self_attn._region_cache.occupied)

    def bytes_per_patch(self) -> int:
        """Per-patch KV bytes across both backbones, computed from the model (v1: 15360,
        VoxCPM2: 36864). k+v * num_layers * num_kv_heads * head_dim * dtype_size, summed."""
        dsz = torch.finfo(self._dtype).bits // 8
        total = 0
        for lm in (self.tts.base_lm, self.tts.residual_lm):
            a = lm.layers[0].self_attn
            total += 2 * len(lm.layers) * a.num_key_value_heads * a.head_dim * dsz
        return total

    def occupied_kv_bytes(self) -> int:
        """Logically-occupied KV bytes across both backbones (the honest memory number)."""
        if self.arm == "full":
            return int(self.tts.base_lm.kv_cache.current_length) * self.bytes_per_patch()
        return cache_occupancy_bytes(self.tts)

    @property
    def sample_rate(self) -> int:
        return self.tts.sample_rate

    @property
    def seconds_per_patch(self) -> float:
        """Audio seconds per generated patch (v1 0.08 s, VoxCPM2 0.16 s)."""
        vae = self.tts.audio_vae
        return self.tts.patch_size * vae.chunk_size / vae.sample_rate
