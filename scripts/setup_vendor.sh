#!/bin/bash
# Reproducible VoxCPM setup: clone the pinned commit, editable-install, and apply
# the GistKV patch (adds max-autotune torch.compile to feat_decoder / estimator /
# audio_vae; adds a compile_lm toggle). See task.md and gistkv/patches/.
set -e
COMMIT=616d3d3e630a9c96c2853250eef91b0f39dcd5fa
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p vendor
[ -d vendor/VoxCPM/.git ] || git clone https://github.com/OpenBMB/VoxCPM.git vendor/VoxCPM
git -C vendor/VoxCPM checkout -q "$COMMIT"
git -C vendor/VoxCPM checkout -q -- . 2>/dev/null || true   # reset any prior patch
git -C vendor/VoxCPM apply "$ROOT/gistkv/patches/voxcpm_optimize.patch"
SETUPTOOLS_SCM_PRETEND_VERSION=2.0.3.post1 uv pip install -e vendor/VoxCPM --no-deps
echo "VoxCPM (pinned $COMMIT) + GistKV compile patch installed."
