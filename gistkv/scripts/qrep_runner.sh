#!/bin/bash
# Run nano_window_test N times (fresh process each = fresh seed, VoxCPM is
# non-deterministic) and append RTF/WER per rep. args: GPU WINDOW COMPILE N OUTFILE
GPU=$1; WIN=$2; COMP=$3; N=$4; OUT=$5
cd /root/gistKV; source .venv/bin/activate
: > "$OUT"
export HF_HOME=/workspace/.hf_home
export MAX_GEN=${MAX_GEN:-3200} MAX_MODEL_LEN=${MAX_MODEL_LEN:-6144}
export GISTKV_REPEAT=${GISTKV_REPEAT:-1} GISTKV_SET=${GISTKV_SET:-long_set}
[ "$COMP" = "1" ] && export TORCHINDUCTOR_CACHE_DIR=/workspace/.inductor_eager
for i in $(seq 1 "$N"); do
  CUDA_VISIBLE_DEVICES=$GPU GISTKV_COMPILE=$COMP GISTKV_WINDOW=$WIN \
    python gistkv/scripts/nano_window_test.py 2>/dev/null \
    | grep -aoE 'RTF=[0-9.]+|WER=[0-9.]+' | tr '\n' ' ' >> "$OUT"
  echo "  rep$i" >> "$OUT"
done
echo DONE >> "$OUT"
