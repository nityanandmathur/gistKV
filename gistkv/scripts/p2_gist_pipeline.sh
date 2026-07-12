#!/bin/bash
# Autonomous rung-2 generalization pipeline: wait for enough long teacher wavs, stop gen,
# rebuild a held-out split, train the gist, report held-out gap closure.
cd /root/gistKV; source .venv/bin/activate
echo "[pipe] waiting for >=60 long (L*) wavs..."
for i in $(seq 1 160); do
  n=$(ls gistkv/data/p2/wavs/L*.wav 2>/dev/null | wc -l)
  d=$(grep -l DONE results/serving/p2_genlong_shard*.log 2>/dev/null | wc -l)
  [ "$n" -ge 60 ] && { echo "[pipe] have $n L-wavs"; break; }
  [ "$d" -ge 4 ] && { echo "[pipe] all shards done ($n L-wavs)"; break; }
  sleep 30
done
# stop any remaining gen and free GPUs
pgrep -f p2_gen_teacher_data.py | xargs -r kill -9 2>/dev/null; sleep 4
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  tr '\0' ' ' </proc/$pid/cmdline 2>/dev/null | grep -q 'gistKV' && kill -9 $pid 2>/dev/null
done
sleep 5
# rebuild held-out split from L wavs (pair L####.wav to its long text)
python3 - <<'PY'
import json, glob, os, random
random.seed(3)
texts={j["id"]:j["text"] for j in (json.loads(l) for l in open("gistkv/data/p2/long_train_texts.jsonl"))}
rows=[{"text":texts[os.path.splitext(os.path.basename(w))[0]], "audio":os.path.abspath(w)}
      for w in sorted(glob.glob("gistkv/data/p2/wavs/L*.wav"))
      if os.path.splitext(os.path.basename(w))[0] in texts]
random.shuffle(rows)
nval=max(12, len(rows)//6)
open("gistkv/data/p2/lval.jsonl","w").write("\n".join(json.dumps(r) for r in rows[:nval])+"\n")
open("gistkv/data/p2/ltrain.jsonl","w").write("\n".join(json.dumps(r) for r in rows[nval:])+"\n")
print(f"[pipe] split: {len(rows)-nval} ltrain, {nval} lval")
PY
echo "[pipe] launching gist generalization training..."
CUDA_VISIBLE_DEVICES=4 python gistkv/scripts/p2_distill_gist.py --window 256 --steps 1000 --lr 5e-4 \
  --out gistkv/data/p2/gist_W256.pt >> results/serving/p2_gist_gen.log 2>&1
echo "[pipe] DONE"
