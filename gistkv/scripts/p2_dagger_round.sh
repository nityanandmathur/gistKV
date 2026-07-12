#!/bin/bash
# One DAgger round: generate with INIT gist -> retrain gist on those -> WER n=4.
# args: TAG INIT_CKPT   e.g.  bash p2_dagger_round.sh 2 gistkv/data/p2/gist_dagger.pt
set -u
TAG=$1; INIT=$2; W=${3:-256}
cd /root/gistKV; source /root/gistKV/.venv/bin/activate
G=gistkv/data/p2
echo "[r$TAG] gen with $INIT ..."
for k in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((k+4)) GISTW=$W nohup python gistkv/scripts/p2_dagger_gen.py --shard $k --nshards 4 \
    --gist_ckpt $INIT --tag $TAG > results/serving/dgen${TAG}_$k.log 2>&1 &
done
for i in $(seq 1 160); do
  n=$(ls $G/wavs_dagger$TAG/*.wav 2>/dev/null | wc -l)
  d=$(grep -l DONE results/serving/dgen${TAG}_*.log 2>/dev/null | wc -l)
  [ "$n" -ge 40 ] && break
  [ "$d" -ge 4 ] && break
  sleep 30
done
pkill -9 -f p2_dagger_gen.py 2>/dev/null; sleep 4
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  tr '\0' ' ' </proc/$pid/cmdline 2>/dev/null | grep -q p2_dagger_gen && kill -9 $pid 2>/dev/null
done; sleep 5
python3 -c "
import json, glob
rows=[]
for f in glob.glob('$G/dmanifest${TAG}_shard*.jsonl'): rows+=[json.loads(l) for l in open(f)]
seen=set(); rows=[r for r in rows if not (r['audio'] in seen or seen.add(r['audio']))]
open('$G/dtrain$TAG.jsonl','w').write('\n'.join(json.dumps(r) for r in rows)+'\n'); print('[r$TAG] dtrain:', len(rows))
"
echo "[r$TAG] retraining (warm-start $INIT) ..."
CUDA_VISIBLE_DEVICES=4 python gistkv/scripts/p2_distill_gist.py --steps 1500 --lr 1e-3 \
  --window $W --gate_only 1 --init $INIT --train_manifest dtrain$TAG --val_manifest lval \
  --out $G/gist_dagger$TAG.pt > results/serving/dtrain$TAG.log 2>&1
echo "[r$TAG] WER ..."
CUDA_VISIBLE_DEVICES=4 python gistkv/scripts/p2_eval.py --arm w256_gist --window $W --set long --reps 4 \
  --gist_ckpt $G/gist_dagger$TAG.pt --out results/serving/wer_dagger$TAG.jsonl > results/serving/wer_dagger$TAG.log 2>&1
echo "[r$TAG] DONE"
grep -aoE 'WER mean=[0-9.]+[^\n]*' results/serving/wer_dagger$TAG.log | tail -1
