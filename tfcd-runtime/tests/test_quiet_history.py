"""Distinguish vote changes, actual switches and gains over both mirror controls."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_quiet_history as audit
import quiet_history_eval as tape
import quiet_history_scores as score


@pytest.mark.parametrize(
    "key,margin,fast,slow,want",
    [
        ("A", 0.2, 0.0, 0.029, [0, 0, 0, 0]),
        ("A", 0.201, 0.0, 0.029, [1, 1, 0, 0]),
        ("N", 0.201, 0.0, 0.029, [0, 0, 0, 0]),
        ("N", 0.201, 1.1, 0.029, [1, 0, 0, 0]),
        ("A", 1.0, 1.1, 0.03, [0, 0, 0, 0]),
        ("V", 0.21, 1.0595, 0.0489, [0, 0, 1, 0]),
        ("B", 0.21, 1.0595, 0.0489, [1, 0, 1, 1]),
        ("M", 0.21, 1.0595, 0.0489, [0, 0, 1, 0]),
        ("B", 1.1, 1.01, 0.10, [0, 0, 0, 0]),
        ("M", 1.1, 1.01, 0.10, [1, 0, 0, 1]),
        ("M", 1.1, 1.1, 0.10, [1, 0, 0, 0]),
        ("U", 0.21, 1.01, 0.106799, [1, 0, 1, 1]),
        ("U", 0.21, 1.01, 0.1068, [0, 0, 0, 0]),
        ("B", -0.8, 1.09, 0.070, [0, 0, 0, 0]),
    ],
)
def test_thresholds(key, margin, fast, slow, want):
    assert audit.conditions(key, margin, fast, slow) == want


@pytest.mark.parametrize("key", tape.NAMES)
def test_old_driver_sees_identical_actions_to_the_control(tmp_path, key):
    models, x, y = tape.fixture()
    lib = tape.direct(tmp_path, key)
    (tmp_path / "other").mkdir()
    control = tape.native(audit.unobserved(tmp_path / "other", key))
    a, b = hashlib.sha256(), hashlib.sha256()
    h = list(score.votes(x[0], y[0], x[0, :0], lengths=(48, 64)))[-1][0]
    inputs = models[0], x[0], y[0], list(map(int, h))
    act, ctx, counts = score.replay(lib, *inputs, a)
    ref, states, expected = audit.series(control, key, *inputs, b)
    assert a.digest() == b.digest()
    assert np.array_equal(act, ref) and np.array_equal(ctx, states)
    assert counts == expected


def test_mirrors_and_worst_retention_cannot_be_replaced_by_aggregate_gain():
    cases = {}
    for start in (*score.SEEDS, *score.FRESH):
        for world in ("fixed", "reversing"):
            results = {k: [20] for k in tape.NAMES}
            cases[f"{start}/{world}"] = dict(
                baselines=[20], methods=results, rows=[[20, 20, 20, *results.values()]]
            )
    panels = {
        f"{k}/{i}": dict(
            robust=80,
            sustained=80,
            passed=True,
            rows=[dict(clean=[0, 0, 0, 0, 680], loss=0), dict(clean=[0, 0, 0, 0, 679], loss=0)],
        )
        for k in tape.NAMES
        for i in range(4)
    }

    def verdict():
        report = score.gates(cases, panels)
        assert report == audit.decision(cases, panels)
        return report["claim"]

    assert not verdict()
    cases["20200/fixed"]["methods"]["B"][0] += 1
    assert verdict()
    rows = panels["B/0"]["rows"]
    rows[0]["clean"][4] -= 1
    rows[1]["clean"][4] += 1
    assert not verdict()
    rows.reverse()
    assert verdict()
    panels["B/2"]["passed"] = False
    assert not verdict()


def test_no_implicit_arm():
    with pytest.raises(RuntimeError):
        tape.source("wrong")
