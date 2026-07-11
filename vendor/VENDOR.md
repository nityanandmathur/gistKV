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
