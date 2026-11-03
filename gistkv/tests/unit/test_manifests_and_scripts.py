"""Data-split hygiene + every P5 script at least parses (scripts need a GPU to run)."""
import json
import pathlib
import py_compile
import subprocess

import pytest

from gistkv.src.train.manifests import read_shards, split, write_jsonl

ROOT = pathlib.Path(__file__).resolve().parents[3]


def test_merge_dedupes_sorts_and_holds_out_the_last_ids(tmp_path):
    (tmp_path / "manifest_shard0.jsonl").write_text("".join(json.dumps({"id": i, "audio": i}) + "\n" for i in ["c", "a"]))
    (tmp_path / "manifest_shard1.jsonl").write_text("".join(json.dumps({"id": i, "audio": i}) + "\n" for i in ["b", "a", "d"]))
    rows = read_shards(tmp_path)
    assert [r["id"] for r in rows] == ["a", "b", "c", "d"]
    tr, va = split(rows, n_val=1)
    assert [r["id"] for r in va] == ["d"] and len(tr) == 3


def test_dagger_split_never_trains_on_teacher_val_ids():
    rows = [{"id": x} for x in "abcdef"]
    tr, va = split(rows, n_val=0, exclude_ids=["e", "f"])
    assert {r["id"] for r in tr} == set("abcd") and va == []


def test_split_fails_loud_when_nothing_is_left():
    with pytest.raises(ValueError):
        split([{"id": "a"}], n_val=1)
    with pytest.raises(FileNotFoundError):
        read_shards("/nonexistent-dir")


def test_write_jsonl_skips_dev_null(tmp_path):
    write_jsonl("/dev/null", [{"id": 1}])
    write_jsonl(str(tmp_path / "x" / "y.jsonl"), [{"id": 1}])
    assert (tmp_path / "x" / "y.jsonl").read_text().strip() == '{"id": 1}'


_COMPILE = (sorted((ROOT / "gistkv" / "scripts").glob("p5_*.py")) + [ROOT / "gistkv/scripts/_paths.py",
            ROOT / "gistkv/scripts/run_experiment.py", ROOT / "docs/build_experiments.py"]
            + sorted((ROOT / "gistkv" / "src").rglob("*.py"))
            + sorted((ROOT / "vendor/nanovllm-voxcpm/nanovllm_voxcpm").rglob("*.py")))


@pytest.mark.parametrize("path", _COMPILE, ids=lambda p: str(p.relative_to(ROOT)))
def test_python_script_compiles(path):
    py_compile.compile(str(path), doraise=True)


@pytest.mark.parametrize("path", sorted((ROOT / "gistkv" / "scripts").glob("p5_*.sh")), ids=lambda p: p.name)
def test_shell_script_parses(path):
    assert subprocess.run(["bash", "-n", str(path)]).returncode == 0
