"""Behavior of the offline conditional controls, without privileged truth or cut times."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_locality import assess
from locality_eval import decide
from witness_route_eval import MISSING, MIXED, OPPOSITE, SAME


def run(z, *, head=None, force=(), votes=5):
    warm = [0, 1] * 5 if head is None else head
    w = len(warm)
    n = len(z) + w
    x = np.zeros((n, 4))
    x[:, 1] = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    forced = [int(t in force) for t in range(n)]
    local = [1] * n
    shared = [0] * n
    row = dict(
        reported=warm + z,
        forced=forced,
        warm=w,
        local=local,
        candidate=shared,
        route=dict(votes=[0] * w + [votes] * len(z), state=[0] * n, pick=local),
        native=local,
        knn48=local,
        scoped=dict(action=local),
        truth=[0] * n,
        world="fixed",
        arm="survey",
        person=0,
        changes=[],
        cuts=[12, 16],
    )
    row["region"] = decide(x, w, row["route"]["votes"], row["reported"], shared, local, forced)
    return row, x


def test_reversal_is_assessed_in_the_current_region():
    row, x = run([0, 1] * 18)
    d = row["region"]
    assert d["state"][-2:] == [OPPOSITE, SAME]
    assert not any(d["all_flip"][-12:])
    assert d["pick"][-12:] == [0, 1] * 6
    assess(row, x, {})


def test_identical_prefix_and_no_uses_of_a_missing_outcome():
    a, _ = run([0] * 9 + [1] * 8)
    b, _ = run([0] * 17)
    for key, values in a["region"].items():
        assert values[:20] == b["region"][key][:20]
    c, _ = run([0] * 9 + [None, 1])
    assert c["region"]["state"][-1] == MIXED
    assert c["region"]["pick"][-1] == 1


def test_support_and_native_fallback_override_regional_evidence():
    a, _ = run([0] * 12, head=[1] * 10)
    b, _ = run([0] * 12, votes=3)
    for row in (a, b):
        assert set(row["region"]["state"]) == {MISSING}
        assert row["region"]["pick"] == row["local"]
    row, _ = run([0] * 12, force=[20])
    assert row["region"]["state"][-3:] == [OPPOSITE, MISSING, MIXED]
    assert row["region"]["pick"][-3:] == [0, 1, 1]


def test_both_capitals_use_only_settled_disagreements():
    row, x = run([0] * 14)
    assert row["region"]["unresolved"][10:] == [1] * 12 + [0] * 2
    assert row["region"]["capital"][10:] == [1] * 12 + [0] * 2
    assess(row, x, {})
    row["region"]["capital"][21] = 0
    with pytest.raises(ValueError, match="conditional prediction"):
        assess(row, x, {})
