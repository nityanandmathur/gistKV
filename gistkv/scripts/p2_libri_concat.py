"""Concatenate consecutive same-chapter LibriTTS-R utterances into long-form (~90s)
segments so the bounded sink+window cache actually evicts (short utts don't). Saves
long wavs + a (text, audio) manifest for the scaled full fine-tune."""
import os, sys, glob, json, re, argparse
sys.path.insert(0, "/root/gistKV")
import numpy as np, soundfile as sf

LIBRI = "/workspace/libritts_r/LibriTTS_R/train-clean-100"
OUT = "/workspace/libritts_r/long"
DATA = "/root/gistKV/gistkv/data/p2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_s", type=float, default=90.0)
    ap.add_argument("--max_segments", type=int, default=4000)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    # group utterances by chapter dir, sort by utterance/segment index
    chapters = {}
    for txt in glob.glob(f"{LIBRI}/*/*/*.normalized.txt"):
        wav = txt.replace(".normalized.txt", ".wav")
        if not os.path.exists(wav):
            continue
        d = os.path.dirname(txt)
        chapters.setdefault(d, []).append(txt)
    seg_id = 0
    manifest = []
    for d, txts in sorted(chapters.items()):
        txts.sort(key=lambda p: [int(x) for x in re.findall(r"\d+", os.path.basename(p))])
        buf_wav, buf_txt, dur = [], [], 0.0
        sr0 = None
        for txt in txts:
            wav = txt.replace(".normalized.txt", ".wav")
            try:
                a, sr = sf.read(wav)
            except Exception:
                continue
            sr0 = sr
            buf_wav.append(a.astype(np.float32)); buf_txt.append(open(txt).read().strip())
            dur += len(a) / sr
            if dur >= args.target_s:
                seg = np.concatenate(buf_wav); p = f"{OUT}/seg{seg_id:05d}.wav"
                sf.write(p, seg, sr0)
                manifest.append({"text": " ".join(buf_txt), "audio": p})
                seg_id += 1; buf_wav, buf_txt, dur = [], [], 0.0
                if seg_id >= args.max_segments:
                    break
        if seg_id >= args.max_segments:
            break
    nval = max(40, len(manifest) // 20)
    import random; random.Random(0).shuffle(manifest)
    open(f"{DATA}/libri_val.jsonl", "w").write("\n".join(json.dumps(r) for r in manifest[:nval]) + "\n")
    open(f"{DATA}/libri_train.jsonl", "w").write("\n".join(json.dumps(r) for r in manifest[nval:]) + "\n")
    durs = [len(sf.SoundFile(r["audio"])) / sf.SoundFile(r["audio"]).samplerate for r in manifest[:50]]
    print(f"[concat] {len(manifest)} segments (~{np.median(durs):.0f}s median), {len(manifest)-nval} train / {nval} val", flush=True)


if __name__ == "__main__":
    main()
