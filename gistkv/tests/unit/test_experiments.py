"""The registry must be runnable as written: every arm is a real GistKVModel config,
every server env var is one the server reads, commands render completely, the runner
enforces dependencies, and the analysis scripts work on (synthetic) grid output."""
import ast
import json
import os
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

from gistkv.experiments import registry

ROOT = pathlib.Path(__file__).resolve().parents[3]
PY = sys.executable


@pytest.fixture(scope="module")
def reg():
    return registry.load()


def test_registry_is_valid(reg):
    assert registry.validate(reg) == []


def test_grid_expansion_shards_over_gpus(reg):
    steps = registry.expand(reg, "E2", "/r", 3)
    waves = steps[0]
    assert len(waves) == 12 and all(len(w) == 3 for w in waves)
    for w in waves:
        assert [j["gpu"] for j in w] == [0, 1, 2]
        for j in w:
            arm_json = re.search(r"--arm '(.*?)'", j["cmd"]).group(1)
            assert isinstance(json.loads(arm_json), dict)
            assert "--nshards 3" in j["cmd"] and "{" not in j["cmd"].replace(arm_json, "")


def test_placeholders_and_server_env_render(reg):
    jobs = [j for wave in registry.expand(reg, "E6", "/runs", 8)[0] for j in wave]
    gist = next(j for j in jobs if j["name"].endswith("srv_gist_w256b"))
    assert gist["env"]["GISTKV_GIST_CKPT"] == "/runs/p5/ckpt/gist_v2_W256_b256_dagger.pt"
    with pytest.raises(KeyError):
        registry.render("python x.py --out {NOPE}", {"RUNS": "/r"})


def _init_params(path, cls):
    tree = ast.parse(path.read_text())
    c = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    init = next(n for n in c.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    return {a.arg for a in init.args.args[1:]}


def test_every_arm_is_a_valid_gistkvmodel_config(reg):
    params = _init_params(ROOT / "gistkv/src/serve/generate.py", "GistKVModel")
    for tag, arm in reg["arms"].items():
        unknown = set(arm["kwargs"]) - params
        assert not unknown, f"{tag}: {unknown} not GistKVModel parameters"


def test_every_server_env_var_is_read_by_the_server(reg):
    src = "".join(p.read_text() for p in (ROOT / "vendor/nanovllm-voxcpm/nanovllm_voxcpm").rglob("*.py"))
    for tag, arm in reg["server_arms"].items():
        for k in arm["env"]:
            assert f'"{k}"' in src, f"{tag}: {k} is never read by the server"


def _run(args, runs, ok=True):
    env = dict(os.environ, GISTKV_RUNS=str(runs))
    p = subprocess.run([PY, *args], cwd=ROOT, env=env, capture_output=True, text=True)
    assert (p.returncode == 0) == ok, p.stdout + p.stderr
    return p.stdout


def test_runner_dry_run_and_dependency_gate(tmp_path):
    out = _run(["gistkv/scripts/run_experiment.py", "show", "E4", "--ngpu", "2"], tmp_path)
    assert "CUDA_VISIBLE_DEVICES=1" in out and "p5_summarize.py" in out
    _run(["gistkv/scripts/run_experiment.py", "run", "E4", "--ngpu", "2"], tmp_path, ok=False)   # needs E2, E3
    assert not (tmp_path / "p5" / "status" / "E4.json").exists()


def test_runner_executes_a_cpu_experiment_and_writes_marker(tmp_path, monkeypatch):
    """Run a real experiment end to end through the runner with a throwaway registry."""
    import yaml
    reg = {"version": 1, "paths": {}, "arms": {}, "server_arms": {}, "experiments": [
        {"id": "T0", "title": "t", "why": "w", "needs": [], "resources": {"gpu": "none", "n_gpu": 0, "est_gpu_hours": 0},
         "steps": [{"run": f"{PY} -c \"open('{{RUNS}}/ok.txt','w').write('1')\""}], "outputs": [], "pass": "p", "on_fail": "f"}]}
    path = tmp_path / "reg.yaml"
    path.write_text(yaml.safe_dump(reg))
    monkeypatch.setattr(registry, "REGISTRY", path)
    for wave in registry.expand(reg, "T0", tmp_path, 1)[0]:
        for job in wave:
            assert subprocess.run(job["cmd"], shell=True).returncode == 0
    assert (tmp_path / "ok.txt").read_text() == "1"


def test_docs_page_is_up_to_date_with_registry():
    committed = (ROOT / "docs/experiments.html").read_text()
    subprocess.run([PY, "docs/build_experiments.py"], cwd=ROOT, check=True, capture_output=True)
    assert (ROOT / "docs/experiments.html").read_text() == committed, "run python3 docs/build_experiments.py"
    for e in registry.load()["experiments"]:
        assert f'id="{e["id"].lower()}"' in committed


def _synthetic_grid(d):
    rng = np.random.default_rng(0)
    rows = []
    for arm, base, kv in (("full", 0.05, 90.0), ("w256b", 0.30, 20.0), ("gist_w256b", 0.08, 21.0)):
        for i in range(6):
            for s in range(3):
                w = float(max(0.0, base + rng.normal(0, 0.02)))
                rows.append({"arm": arm, "item_id": f"long_{i:04d}", "seed": s, "wer": w, "hit_cap": False,
                             "hyp": "some words here", "kv_mb": kv, "dur_s": 200.0, "wer_curve": [w] * 6})
    (d / "grid.s0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_summarize_and_plots_on_synthetic_grid(tmp_path):
    _synthetic_grid(tmp_path)
    out_dir = tmp_path / "res"
    md = _run(["gistkv/scripts/p5_summarize.py", "--name", "t", "--glob", str(tmp_path / "*.jsonl"),
               "--compare", "w256b:gist_w256b", "full:gist_w256b", "--out_dir", str(out_dir)], tmp_path)
    res = json.loads((out_dir / "t.json").read_text())
    d = res["paired"]["w256b:gist_w256b"]
    assert d["n_pairs"] == 18 and d["delta_mean"]["hi"] < 0          # gist clearly better than its window
    assert "| gist_w256b |" in md and not any(res["missing_pairs"].values())
    _run(["gistkv/scripts/p5_plots.py", "frontier", "--summary", str(out_dir / "t.json"), "--out", str(tmp_path / "f.png")], tmp_path)
    _run(["gistkv/scripts/p5_plots.py", "drift", "--glob", str(tmp_path / "*.jsonl"), "--out", str(tmp_path / "d.png")], tmp_path)
    bench = {"tag": "srv", "rtf_target": 0.5, "max_concurrency": 32,
             "rows": [{"N": n, "rtf_p95": 0.1 * n / 16} for n in (16, 32, 64)]}
    (tmp_path / "b.json").write_text(json.dumps(bench))
    _run(["gistkv/scripts/p5_plots.py", "server", "--bench", str(tmp_path / "b.json"), "--out", str(tmp_path / "s.png")], tmp_path)
    assert all((tmp_path / f).stat().st_size > 1000 for f in ("f.png", "d.png", "s.png"))


def test_listening_kit_round_trip(tmp_path):
    import csv
    import soundfile as sf
    for side in ("a", "b"):
        (tmp_path / side).mkdir()
        for i in range(4):
            sf.write(tmp_path / side / f"long_{i:04d}_s0.wav", np.zeros(16000 * 40, dtype=np.float32), 16000)
    kit = tmp_path / "kit"
    _run(["gistkv/scripts/p5_listening_kit.py", "build", "--a_dir", str(tmp_path / "a"), "--b_dir", str(tmp_path / "b"),
          "--n", "4", "--out", str(kit)], tmp_path)
    public = list(csv.DictReader(open(kit / "public.csv")))
    key = json.loads((kit / "key.json").read_text())["key"]
    assert len(public) == 4 and all(not p["left"].endswith(("_a.wav", "_b.wav")) for p in public)
    assert sf.info(str(kit / "clips" / public[0]["left"])).duration == pytest.approx(20.0)
    with open(tmp_path / "ratings.csv", "w", newline="") as f:      # rater always prefers B
        w = csv.DictWriter(f, fieldnames=["pair_id", "rater_id", "score"])
        w.writeheader()
        for p in public:
            w.writerow({"pair_id": p["pair_id"], "rater_id": "r", "score": 1 if key[p["pair_id"]] == "AB" else -1})
    out = _run(["gistkv/scripts/p5_listening_kit.py", "analyze", "--ratings", str(tmp_path / "ratings.csv"),
                "--key", str(kit / "key.json")], tmp_path)
    assert json.loads(out)["cmos_b_over_a"]["point"] == pytest.approx(1.0)
