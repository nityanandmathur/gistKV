#!/bin/bash
# Autonomous DAgger round: wait for the gate-only gist to generate its own audio, retrain the
# gist on that self-generated (real free-running) distribution, then WER. Pushes 0.67 -> ?
cd /root/gistKV; source /root/gistKV/.venv/bin/activate
echo "[dag] waiting for >=40 dagger wavs..."
for i in $(seq 1 160); do
  n=$(ls gistkv/data/p2/wavs_dagger/*.wav 2>/dev/null | wc -l)
  d=$(grep -l DONE results/serving/dagger_gen_*.log 2>/dev/null | wc -l)
  [ "$n" -ge 40 ] && { echo "[dag] have $n wavs"; break; }
  [ "$d" -ge 4 ] && { echo "[dag] all shards done ($n wavs)"; break; }
  sleep 30
done
pkill -9 -f p2_dagger_gen.py 2>/dev/null; sleep 4
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  tr '\0' ' ' </proc/$pid/cmdline 2>/dev/null | grep -q 'p2_dagger_gen' && kill -9 $pid 2>/dev/null
done; sleep 5
python3 -c "
import json, glob
rows=[]
for f in glob.glob('gistkv/data/p2/dmanifest_shard*.jsonl'): rows+=[json.loads(l) for l in open(f)]
seen=set(); rows=[r for r in rows if not (r['audio'] in seen or seen.add(r['audio']))]
open('gistkv/data/p2/dtrain.jsonl','w').write('\n'.join(json.dumps(r) for r in rows)+'\n')
print('[dag] dtrain:', len(rows))
"
echo "[dag] retraining gist on self-generated audio (DAgger)..."
CUDA_VISIBLE_DEVICES=4 python gistkv/scripts/p2_distill_gist.py --window 256 --steps 1500 --lr 1e-3 \
  --gate_only 1 --init gistkv/data/p2/gist_gateonly.pt --train_manifest dtrain --val_manifest lval \
  --out gistkv/data/p2/gist_dagger.pt > results/serving/dagger_train.log 2>&1
echo "[dag] TRAIN DONE; running WER..."
CUDA_VISIBLE_DEVICES=4 python gistkv/scripts/p2_eval.py --arm w256_gist --set long --reps 2 \
  --gist_ckpt gistkv/data/p2/gist_dagger.pt --out results/serving/wer_dagger.jsonl > results/serving/dagger_wer.log 2>&1
echo "[dag] DONE"
grep -aoE 'WER mean=[0-9.]+[^\n]*' results/serving/dagger_wer.log 2>/dev/null | tail -1
