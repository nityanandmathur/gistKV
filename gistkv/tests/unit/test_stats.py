"""Stats must (a) center on the right value, (b) widen when items disagree — the
reason we cluster by item — and (c) refuse bad input instead of hiding it."""
import numpy as np
import pytest

from gistkv.src.eval import stats


def _recs(arm, item_vals, hit_cap=False):
    return [{"arm": arm, "item_id": f"i{i}", "seed": s, "wer": v, "hit_cap": hit_cap}
            for i, vals in enumerate(item_vals) for s, v in enumerate(vals)]


def test_cluster_bootstrap_covers_point_and_is_deterministic():
    vals = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    items = ["a", "a", "b", "b", "c", "c"]
    a = stats.cluster_bootstrap(vals, items, seed=1)
    b = stats.cluster_bootstrap(vals, items, seed=1)
    assert a == b
    assert a["lo"] <= a["point"] <= a["hi"]
    assert a["point"] == pytest.approx(0.35)
    assert not a["iid_fallback"] and a["n_clusters"] == 3


def test_cluster_ci_wider_than_iid_when_items_differ():
    # seeds agree within an item, items disagree -> the honest (cluster) CI must be
    # wider than a CI that pretends all 40 generations are independent.
    vals = np.repeat([0.05, 0.1, 0.6, 0.9], 10)
    items = np.repeat(["a", "b", "c", "d"], 10)
    clus = stats.cluster_bootstrap(vals, items, seed=0)
    iid = stats.cluster_bootstrap(vals, np.arange(40).astype(str), seed=0)
    assert (clus["hi"] - clus["lo"]) > 1.5 * (iid["hi"] - iid["lo"])


def test_single_item_falls_back_to_iid_and_says_so():
    r = stats.cluster_bootstrap([0.1, 0.2, 0.9], ["x", "x", "x"])
    assert r["iid_fallback"] and r["hi"] > r["lo"]


def test_nan_and_empty_fail_loud():
    with pytest.raises(ValueError):
        stats.cluster_bootstrap([0.1, float("nan")], ["a", "b"])
    with pytest.raises(ValueError):
        stats.cluster_bootstrap([], [])


def test_runaway_uses_cap_or_wer_threshold():
    recs = [{"wer": 0.1, "hit_cap": True}, {"wer": 0.6}, {"wer": 0.2}]
    assert stats.runaway_flags(recs).tolist() == [1.0, 1.0, 0.0]


def test_summarize_arm_reports_tail():
    recs = _recs("w512", [[0.05, 0.06, 0.9], [0.05, 0.07, 0.06]])
    s = stats.summarize_arm(recs)
    assert s["n"] == 6 and s["n_items"] == 2
    assert s["median"]["point"] < 0.1 < s["p90"]["point"]       # median fine, tail bad
    assert s["runaway_rate"]["point"] == pytest.approx(1 / 6)


def test_paired_delta_detects_consistent_improvement():
    a = _recs("w256", [[0.4, 0.5, 0.45]] * 4)
    b = _recs("gist", [[0.2, 0.3, 0.25]] * 4)
    d = stats.paired_delta(a, b)
    assert d["n_pairs"] == 12 and d["frac_b_better"] == 1.0
    assert d["delta_mean"]["hi"] < 0 and d["sign_test_p"] < 0.001


def test_paired_delta_reports_unpaired():
    a = _recs("a", [[0.1, 0.2]])
    b = _recs("b", [[0.1]])
    d = stats.paired_delta(a, b)
    assert d["n_pairs"] == 1 and d["unpaired_a"] == 1


def test_sign_test_values():
    assert stats.sign_test_p(5, 5) == 1.0
    assert stats.sign_test_p(10, 0) == pytest.approx(2 / 1024)


def test_coverage_report_flags_missing_pairs():
    recs = _recs("a", [[0.1, 0.2]]) + _recs("b", [[0.1]])
    cov = stats.coverage_report(recs)
    assert cov["a"] == [] and cov["b"] == [("i0", 1)]


def test_markdown_table_has_every_arm():
    recs = _recs("full", [[0.05, 0.06]] * 2) + _recs("w512", [[0.06, 0.5]] * 2)
    summ = {a: stats.summarize_arm(r) for a, r in stats.group_by(recs).items()}
    md = stats.markdown_table(summ)
    assert "| full |" in md and "| w512 |" in md and "runaway rate" in md
