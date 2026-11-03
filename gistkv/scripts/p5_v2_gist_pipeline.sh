#!/bin/bash
# P5 · VoxCPM2 gist pipeline (experiment E3 in gistkv/experiments/experiments.yaml):
#   1. teacher data   : full attention speaks the training texts (WER-filtered), 12 held out
#   2. round 0        : gate-only gist distilled on the teacher data
#   3. DAgger gen     : the round-0 gist speaks the training texts (its own drift)
#   4. DAgger retrain : warm start from round 0, validated on the teacher hold-out
# Every step is skipped if its output exists, so the script is resumable.
#
# Usage: bash gistkv/scripts/p5_v2_gist_pipeline.sh W BLOCK NGPU     e.g.  256 256 8
#        BLOCK=0 trains an exact-window gist (plain-PyTorch decode); 256 matches nanovllm.
set -euo pipefail
W=${1:-256}; BS=${2:-256}; NGPU=${3:-8}
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
RUNS=${GISTKV_RUNS:-$ROOT/runs}
D=$RUNS/p5/data; C=$RUNS/p5/ckpt; L=$RUNS/p5/logs
TEXTS=${TEXTS:-gistkv/data/p5/train_texts_x3.jsonl}
STEPS=${STEPS:-1500}
TAG=W${W}_b${BS}
mkdir -p "$D" "$C" "$L"
[ -f "$TEXTS" ] || { echo "missing $TEXTS — run experiment E0 (p5_build_sets.py) first"; exit 1; }

gen() {  # gen ARM OUT_DIR [extra args...] : one shard per GPU, wait for all, fail if any failed
  local arm=$1 out=$2; shift 2
  local pids=()
  for k in $(seq 0 $((NGPU - 1))); do
    CUDA_VISIBLE_DEVICES=$k python gistkv/scripts/p5_v2_gen.py --arm "$arm" --texts "$TEXTS" \
      --out_dir "$out" --shard "$k" --nshards "$NGPU" "$@" > "$L/gen_$(basename "$out")_$k.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
}

if [ ! -f "$D/teacher_train.jsonl" ]; then
  echo "[E3] 1/4 teacher generation on $NGPU GPUs"
  gen full "$D/teacher" --max_wer 0.3
  python gistkv/scripts/p5_merge_manifests.py --in_dir "$D/teacher" \
    --train "$D/teacher_train.jsonl" --val "$D/teacher_val.jsonl" --n_val 12
fi

if [ ! -f "$C/gist_v2_$TAG.pt" ]; then
  echo "[E3] 2/4 round-0 gate-only gist ($TAG)"
  CUDA_VISIBLE_DEVICES=0 python gistkv/scripts/p5_v2_distill_gist.py --window "$W" --block_size "$BS" \
    --steps "$STEPS" --train_manifest "$D/teacher_train.jsonl" --val_manifest "$D/teacher_val.jsonl" \
    --out "$C/gist_v2_$TAG.pt" 2>&1 | tee "$L/train_$TAG.log"
fi

if [ ! -f "$D/dagger_${TAG}_train.jsonl" ]; then
  echo "[E3] 3/4 DAgger generation with the round-0 gist"
  gen gist "$D/dagger_$TAG" --window "$W" --block_size "$BS" --gist_ckpt "$C/gist_v2_$TAG.pt"
  python gistkv/scripts/p5_merge_manifests.py --in_dir "$D/dagger_$TAG" \
    --train "$D/dagger_${TAG}_train.jsonl" --exclude "$D/teacher_val.jsonl"
fi

if [ ! -f "$C/gist_v2_${TAG}_dagger.pt" ]; then
  echo "[E3] 4/4 DAgger retrain (warm start)"
  CUDA_VISIBLE_DEVICES=0 python gistkv/scripts/p5_v2_distill_gist.py --window "$W" --block_size "$BS" \
    --steps "$STEPS" --init "$C/gist_v2_$TAG.pt" --train_manifest "$D/dagger_${TAG}_train.jsonl" \
    --val_manifest "$D/teacher_val.jsonl" --out "$C/gist_v2_${TAG}_dagger.pt" 2>&1 | tee "$L/train_${TAG}_dagger.log"
fi
echo "[E3] done: $C/gist_v2_${TAG}_dagger.pt (evaluate with experiment E4)"
