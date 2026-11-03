"""Run a P5 experiment from gistkv/experiments/experiments.yaml.

  python gistkv/scripts/run_experiment.py list
  python gistkv/scripts/run_experiment.py check                 # validate the registry
  python gistkv/scripts/run_experiment.py show E4 --ngpu 8      # print the exact commands
  python gistkv/scripts/run_experiment.py run E4 --ngpu 8 [--dry-run] [--force]

`run` refuses to start until every experiment in `needs` has a success marker
({RUNS}/p5/status/<id>.json) unless --force. Each job logs to {RUNS}/p5/logs/<id>/<name>.log
and gets CUDA_VISIBLE_DEVICES=<gpu>. If any job of a wave fails, the run stops and lists
the failing logs (fail loud); the marker is written only when every step succeeded.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys

import _paths
from gistkv.experiments import registry


def _commit():
    try:
        return subprocess.check_output(["git", "-C", str(_paths.ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def cmd_list(reg):
    print(f"{'id':5} {'GPU-h':>6} {'GPUs':>4}  needs        title")
    for e in reg["experiments"]:
        r = e["resources"]
        print(f"{e['id']:5} {r['est_gpu_hours']:>6} {r['n_gpu']:>4}  {','.join(e['needs']) or '-':12} {e['title']}")
    print(f"total estimated GPU-hours: {registry.total_gpu_hours(reg)}")


def run_wave(wave, log_dir, dry):
    procs = []
    for job in wave:
        env = dict(os.environ, **job["env"])
        if job["gpu"] is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(job["gpu"])
        prefix = " ".join(f"{k}={v}" for k, v in job["env"].items())
        gpu = f"CUDA_VISIBLE_DEVICES={job['gpu']} " if job["gpu"] is not None else ""
        print(f"  $ {gpu}{prefix + ' ' if prefix else ''}{job['cmd']}", flush=True)
        if dry:
            continue
        log = open(os.path.join(log_dir, job["name"] + ".log"), "w")
        procs.append((job, subprocess.Popen(job["cmd"], shell=True, env=env, cwd=_paths.ROOT,
                                            stdout=log, stderr=subprocess.STDOUT), log))
    failed = []
    for job, p, log in procs:
        if p.wait() != 0:
            failed.append(log.name)
        log.close()
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "check", "show", "run"])
    ap.add_argument("exp", nargs="?")
    ap.add_argument("--ngpu", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    reg = registry.load()
    if args.cmd == "list":
        return cmd_list(reg)
    if args.cmd == "check":
        probs = registry.validate(reg)
        print("\n".join(probs) if probs else "registry OK")
        sys.exit(1 if probs else 0)
    if not args.exp:
        sys.exit("give an experiment id")
    e = registry.experiment(reg, args.exp)
    status_dir = _paths.run_dir("p5", "status")
    missing = [n for n in e["needs"] if not (status_dir / f"{n}.json").exists()]
    dry = args.dry_run or args.cmd == "show"
    if missing and not (args.force or dry):
        sys.exit(f"{args.exp} needs {missing} first (or --force)")
    print(f"== {e['id']}: {e['title']}  (est. {e['resources']['est_gpu_hours']} GPU-h)\n   pass: {e['pass']}")
    log_dir = str(_paths.run_dir("p5", "logs", e["id"]))
    for si, waves in enumerate(registry.expand(reg, args.exp, _paths.RUNS, args.ngpu)):
        print(f"-- step {si + 1}", flush=True)
        for wave in waves:
            failed = run_wave(wave, log_dir, dry)
            if failed:
                sys.exit("FAILED jobs, see:\n  " + "\n  ".join(failed))
    if not dry:
        json.dump({"id": e["id"], "finished": datetime.datetime.now().isoformat(timespec="seconds"),
                   "commit": _commit(), "ngpu": args.ngpu}, open(status_dir / f"{e['id']}.json", "w"), indent=2)
        print(f"== {e['id']} done. Check the pass criterion above against its outputs: {e['outputs']}")


if __name__ == "__main__":
    main()
