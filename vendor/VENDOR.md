# Vendored dependencies (with GistKV changes)

These upstream repos are vendored (source only, `.git` stripped) so the GistKV
changes are reproducible without a separate clone+patch step. Editable-installed
into the project venv (see scripts/setup_vendor.sh).

- **VoxCPM** — pinned upstream commit `616d3d3e630a9c96c2853250eef91b0f39dcd5fa`
  (github.com/OpenBMB/VoxCPM). GistKV change: `optimize()` in
  `src/voxcpm/model/voxcpm.py` adds max-autotune torch.compile of the diffusion
  head + VAE (+ a `compile_lm` toggle). See gistkv/patches/voxcpm_optimize.patch.

- **nanovllm-voxcpm** — pinned upstream commit
  `4f520cb4f1c9a00c4f675eec939a6d46d564a1b9` (github.com/a710128/nanovllm-voxcpm).
  GistKV change: sink+window KV eviction (bounded per-stream KV in the paged-KV
  serving stack) + max-autotune compile of diffusion head + VAE.
  See gistkv/patches/nanovllm_gistkv.patch.

Reproduce: `pip install -e vendor/VoxCPM vendor/nanovllm-voxcpm --no-deps` (Blackwell
needs flash-attn built from source; nanovllm's loader is safetensors-only, so run
gistkv/scripts/convert_ckpt_safetensors.py for the v1 checkpoint).

## P5 additions (2026-11-03) — `gistkv/patches/nanovllm_gistkv_p5.patch`

Applies on top of the P3/P4 GistKV changes (`git apply` inside the nanovllm-voxcpm root).
All behaviour is opt-in through environment variables; with none set the server is unchanged.

- **Server gist** (`GISTKV_GIST_CKPT=<p5_v2_distill_gist.py checkpoint>`, needs `GISTKV_WINDOW`):
  new `engine/gist_pool.py` (fp32 per-slot state, fold/read ops). `evict_middle` records the
  evicted blocks; the runner folds them in `prepare_decode_context` *before* the forward can
  reuse them, and `Attention` adds the gated readout in decode. CUDA-graph safe (static
  `gist_slots` buffer, all-zero dummy slot). Slots: `GISTKV_GIST_SLOTS` (default 2×max_num_seqs),
  charged to the KV budget. Tensor parallel size 1 only; the checkpoint's window/block_size
  must match the server (checked at load).
- **Admission reservation** (`GISTKV_RESERVE=1`): a stream is admitted only if the pool can hold
  every running stream's maximum footprint plus its own (`Sequence.max_blocks`, set by the v2
  engine: sink + window + 1 blocks for bounded streams), so decode never preempts.
- **Preemption accounting**: `Scheduler.num_preemptions`, optional `GISTKV_STATS_FILE` log line
  per preemption; a preempted gist stream releases its slot and rebuilds it after re-prefill.

Tests: `gistkv/tests/unit/test_server_gist.py` (CPU: pool math vs the reference decode gist;
real Scheduler/BlockManager), `gistkv/tests/gpu/test_server_gist_gpu.py` (flash-attn paged decode
with the gist vs an explicit reference; end-to-end VoxCPM2 server smoke).
