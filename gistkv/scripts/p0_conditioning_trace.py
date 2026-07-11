"""P0 audit — dynamic conditioning trace of the local diffusion head.

task.md Phase-0 audit Q3: "hook every tensor input to the head for 20 generation
steps. List exactly which backbone positions / hiddens it reads."

We hook:
  - tts.feat_decoder (UnifiedCFM.forward)         : the diffusion head entry
  - tts.feat_decoder.estimator (VoxCPMLocDiT.fwd) : the DiT transformer
  - tts.base_lm.forward_step / residual_lm.forward_step : backbone decode steps

Verification claim (audit thesis): none of the head's inputs carry a time
dimension that grows with the generation step. If true, the head reads only the
current step's backbone hidden (mu) + the previous patch (cond) + noise (x),
i.e. the surgery is backbone-only.
"""
import os, sys, json, time
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
import torch
from voxcpm import VoxCPM

OUT = "/root/gistKV/results/p0_audit"
os.makedirs(OUT, exist_ok=True)


def tinfo(x):
    if torch.is_tensor(x):
        return {"shape": list(x.shape), "dtype": str(x.dtype), "norm": float(x.float().norm().cpu())}
    return {"repr": repr(x)[:60]}


def main():
    model = VoxCPM.from_pretrained("openbmb/VoxCPM-0.5B", load_denoiser=False, optimize=False, device="cuda")
    tts = model.tts_model

    trace = {"head_calls": [], "estimator_calls": [], "base_lm_steps": [], "residual_lm_steps": []}
    MAXREC = 20  # record first 20 generation steps' worth

    def head_pre_hook(mod, args, kwargs):
        if len(trace["head_calls"]) >= MAXREC:
            return
        rec = {"args": [tinfo(a) for a in args], "kwargs": {k: tinfo(v) for k, v in kwargs.items()}}
        trace["head_calls"].append(rec)

    def est_pre_hook(mod, args, kwargs):
        if len(trace["estimator_calls"]) >= MAXREC * 12:  # many CFM solver sub-steps per head call
            return
        names = ["x", "mu", "t", "cond", "dt"]
        rec = {names[i] if i < len(names) else f"a{i}": tinfo(a) for i, a in enumerate(args)}
        rec.update({k: tinfo(v) for k, v in kwargs.items()})
        trace["estimator_calls"].append(rec)

    def make_step_hook(bucket):
        def hook(mod, args, kwargs):
            if len(trace[bucket]) >= MAXREC:
                return
            names = ["inputs_embeds", "position_id"]
            rec = {names[i] if i < len(names) else f"a{i}": tinfo(a) for i, a in enumerate(args)}
            rec.update({k: tinfo(v) for k, v in kwargs.items()})
            trace[bucket].append(rec)
        return hook

    h1 = tts.feat_decoder.register_forward_pre_hook(head_pre_hook, with_kwargs=True)
    h2 = tts.feat_decoder.estimator.register_forward_pre_hook(est_pre_hook, with_kwargs=True)
    h3 = tts.base_lm.register_forward_pre_hook(  # note: forward_step is a bound method; hook the module's forward_step via wrapper
        lambda *a, **k: None
    )
    h3.remove()
    # forward_step is not nn.Module.forward, so wrap manually
    orig_base_step = tts.base_lm.forward_step
    orig_res_step = tts.residual_lm.forward_step

    def wrap_step(orig, bucket):
        def wrapped(inputs_embeds, position_id, *a, **k):
            if len(trace[bucket]) < MAXREC:
                trace[bucket].append({"inputs_embeds": tinfo(inputs_embeds), "position_id": tinfo(position_id)})
            return orig(inputs_embeds, position_id, *a, **k)
        return wrapped

    tts.base_lm.forward_step = wrap_step(orig_base_step, "base_lm_steps")
    tts.residual_lm.forward_step = wrap_step(orig_res_step, "residual_lm_steps")

    text = "In a distant land beyond the mountains, an old storyteller began to weave a tale that would last for many nights."
    t0 = time.time()
    _ = model.generate(text=text, cfg_value=2.0, inference_timesteps=10, max_len=40, min_len=2)
    gen_t = time.time() - t0

    tts.base_lm.forward_step = orig_base_step
    tts.residual_lm.forward_step = orig_res_step
    h1.remove(); h2.remove()

    # ---- structural facts for the memory math ----
    cfg = tts.config.lm_config
    hd = cfg.hidden_size // cfg.num_attention_heads if cfg.kv_channels is None else cfg.kv_channels
    def kv_bytes_per_pos(n_layers, n_kv_heads, head_dim, dtype_bytes=2):
        return 2 * n_layers * n_kv_heads * head_dim * dtype_bytes
    base_bpp = kv_bytes_per_pos(cfg.num_hidden_layers, cfg.num_key_value_heads, hd)
    res_bpp = kv_bytes_per_pos(tts.config.residual_lm_num_layers, cfg.num_key_value_heads, hd)
    struct = {
        "base_lm": {"n_layers": cfg.num_hidden_layers, "hidden": cfg.hidden_size,
                     "n_heads": cfg.num_attention_heads, "n_kv_heads": cfg.num_key_value_heads,
                     "head_dim": hd, "kv_bytes_per_patch_bf16": base_bpp},
        "residual_lm": {"n_layers": tts.config.residual_lm_num_layers, "n_kv_heads": cfg.num_key_value_heads,
                         "head_dim": hd, "kv_bytes_per_patch_bf16": res_bpp},
        "total_kv_bytes_per_patch_bf16": base_bpp + res_bpp,
        "patch_size": tts.patch_size, "sample_rate": tts.sample_rate,
        "samples_per_patch": 1280, "seconds_per_patch": 1280 / tts.sample_rate,
        "patches_per_second": tts.sample_rate / 1280,
        "max_length_patches": tts.config.max_length,
        "max_seconds_at_maxlen": tts.config.max_length * 1280 / tts.sample_rate,
        "kv_MB_per_5min_stream": (base_bpp + res_bpp) * int(300 * tts.sample_rate / 1280) / 1e6,
    }

    # ---- verification: does any head input grow with step? ----
    def max_time_dim(calls, key):
        vals = []
        for c in calls:
            v = c.get(key)
            if v and "shape" in v and len(v["shape"]) >= 2:
                vals.append(v["shape"][1])
        return vals
    verdict = {
        "num_head_calls_recorded": len(trace["head_calls"]),
        "head_mu_shapes": [c["kwargs"].get("mu", {}).get("shape") for c in trace["head_calls"][:5]],
        "head_cond_shapes": [c["kwargs"].get("cond", {}).get("shape") for c in trace["head_calls"][:5]],
        "estimator_x_time_dims": max_time_dim(trace["estimator_calls"], "x")[:8],
        "estimator_mu_shapes": [c.get("mu", {}).get("shape") for c in trace["estimator_calls"][:5]],
        "base_lm_positions": [c.get("position_id", {}) for c in trace["base_lm_steps"][:6]],
        "residual_lm_positions": [c.get("position_id", {}) for c in trace["residual_lm_steps"][:6]],
        "CLAIM_head_inputs_bounded": "PASS if no head/estimator input time-dim grows with step index",
    }

    result = {"gen_time_s": gen_t, "structural": struct, "verdict": verdict,
              "trace_sample": {k: v[:6] for k, v in trace.items()}}
    with open(os.path.join(OUT, "conditioning_trace.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"structural": struct, "verdict": verdict}, indent=2), flush=True)
    print("WROTE", os.path.join(OUT, "conditioning_trace.json"), flush=True)


if __name__ == "__main__":
    main()
