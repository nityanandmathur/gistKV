"""Load, validate and expand gistkv/experiments/experiments.yaml into runnable jobs.

Step kinds:
  run:      one shell command (the command manages GPUs itself, if any).
  grid:     for each arm, one job per GPU shard (all shards of an arm run in parallel).
  per_arm:  one job per server arm, one GPU each, up to NGPU at a time; env from server_arms.
Placeholders are filled from {RUNS, NGPU, paths...} plus per-job {tag, arm, extra, shard,
nshards, gpu}. An unknown placeholder is an error, never left in a command.
"""
import json
import pathlib
import re
import shlex

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "gistkv" / "experiments" / "experiments.yaml"
_PH = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SCRIPT = re.compile(r"gistkv/scripts/[\w./-]+\.(?:py|sh)")
JOB_KEYS = ("tag", "arm", "extra", "shard", "nshards", "gpu")


def load(path=REGISTRY):
    with open(path) as f:
        return yaml.safe_load(f)


def render(s, ctx):
    def sub(m):
        if m.group(1) not in ctx:
            raise KeyError(f"unknown placeholder {{{m.group(1)}}} in: {s}")
        return str(ctx[m.group(1)])
    return _PH.sub(sub, s)


def _render_obj(obj, ctx):
    if isinstance(obj, str):
        return render(obj, ctx)
    if isinstance(obj, dict):
        return {k: _render_obj(v, ctx) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_render_obj(v, ctx) for v in obj]
    return obj


def context(reg, runs, ngpu):
    ctx = {"RUNS": str(runs), "NGPU": int(ngpu)}
    for k, v in reg.get("paths", {}).items():
        ctx[k] = render(v, ctx)
    return ctx


def experiment(reg, exp_id):
    for e in reg["experiments"]:
        if e["id"] == exp_id:
            return e
    raise KeyError(f"no experiment {exp_id!r}; have {[e['id'] for e in reg['experiments']]}")


def expand(reg, exp_id, runs, ngpu):
    """-> list of steps; a step is a list of waves; a wave is a list of parallel jobs
    {cmd, env, gpu, name}."""
    ctx = context(reg, runs, ngpu)
    steps = []
    for si, step in enumerate(experiment(reg, exp_id)["steps"]):
        if "run" in step:
            steps.append([[{"cmd": render(step["run"], ctx), "env": {}, "gpu": None, "name": f"s{si}"}]])
        elif "grid" in step:
            g = step["grid"]
            waves = []
            for tag in g["arms"]:
                arm = reg["arms"][tag]
                kw = _render_obj(arm["kwargs"], ctx)
                wave = []
                for shard in range(ngpu):
                    jc = dict(ctx, tag=tag, arm=shlex.quote(json.dumps(kw)), extra=arm.get("extra", ""),
                              shard=shard, nshards=ngpu, gpu=shard)
                    wave.append({"cmd": render(g["run"], jc).strip(), "env": {}, "gpu": shard,
                                 "name": f"s{si}_{tag}_{shard}"})
                waves.append(wave)
            steps.append(waves)
        elif "per_arm" in step:
            p = step["per_arm"]
            jobs = []
            for i, tag in enumerate(p["arms"]):
                env = _render_obj(reg["server_arms"][tag]["env"], ctx)
                jc = dict(ctx, tag=tag, arm="", extra="", shard=0, nshards=1, gpu=i % ngpu)
                jobs.append({"cmd": render(p["run"], jc), "env": env, "gpu": i % ngpu, "name": f"s{si}_{tag}"})
            steps.append([jobs[i:i + ngpu] for i in range(0, len(jobs), ngpu)])
        else:
            raise ValueError(f"{exp_id} step {si}: unknown kind {sorted(step)}")
    return steps


def validate(reg, root=ROOT):
    """Return a list of problems (empty = valid)."""
    probs = []
    ids = [e["id"] for e in reg["experiments"]]
    if len(ids) != len(set(ids)):
        probs.append("duplicate experiment ids")
    for e in reg["experiments"]:
        for key in ("id", "title", "why", "needs", "resources", "steps", "outputs", "pass", "on_fail"):
            if key not in e:
                probs.append(f"{e.get('id')}: missing {key}")
        for n in e.get("needs", []):
            if n not in ids:
                probs.append(f"{e['id']}: needs unknown {n}")
        if not isinstance(e.get("resources", {}).get("est_gpu_hours"), (int, float)):
            probs.append(f"{e['id']}: resources.est_gpu_hours must be a number")
        for step in e.get("steps", []):
            body = step.get("run") or (step.get("grid") or step.get("per_arm") or {}).get("run", "")
            for s in _SCRIPT.findall(body):
                if not (root / s).exists():
                    probs.append(f"{e['id']}: script {s} does not exist")
            for a in (step.get("grid") or {}).get("arms", []):
                if a not in reg["arms"]:
                    probs.append(f"{e['id']}: unknown arm {a}")
            for a in (step.get("per_arm") or {}).get("arms", []):
                if a not in reg["server_arms"]:
                    probs.append(f"{e['id']}: unknown server arm {a}")
        try:
            expand(reg, e["id"], "/runs", 2)
        except Exception as ex:  # noqa: BLE001 - reported, not raised
            probs.append(f"{e['id']}: expand failed: {ex}")
    return probs


def total_gpu_hours(reg):
    return sum(e["resources"]["est_gpu_hours"] for e in reg["experiments"])
