"""Test the paired gates with adversarially small losses and branch ties."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import hashlib

import check_policy_immediate as audit
import policy_check_eval as e
import policy_check_scores as s
from negative_split_scores import midpoint


@pytest.mark.parametrize("k", e.KEYS)
def test_locked_intervals_and_address(k):
    key = audit.panel(k)
    val = audit.settings()[k]
    assert val == e.CASES[k]
    row = s.locks()[k]
    assert key.startswith("250/" if k.endswith("5") else "254/")
    if k.startswith("local"):
        assert val is None
    else:
        assert sum(lo <= val < hi for lo, hi in row["passed"]) == 1
        assert midpoint(row["passed"]) == val


@pytest.mark.parametrize("k", e.KEYS)
def test_anchor_bytes_and_orientation(k):
    v = e.CASES[k] or 0
    dig = hashlib.sha256(bytes(595)).hexdigest()
    truth = np.zeros((7, 680), np.uint8)
    parts = [[-32, v, "other"], [v, 32, dig]]
    s.compare_shifted([truth, truth], k, {"retained": [parts, parts]})
    changed = truth.copy()
    changed[6, -1] = 1
    with pytest.raises(RuntimeError, match="shifted anchor"):
        s.compare_shifted([truth, changed], k, {"retained": [parts, parts]})


def sample(change=None):
    now = {w: [[401] * 11 for _ in range(200)] for w in s.WORLDS}
    late = [{"normal": [0] * 4 + [679], "stages": [0] * 4, "paths": 245} for _ in range(81)]
    old = {
        "order": [*s.CONTROLS, "m7", "n5"],
        "now": {w: [[400] * 5 for _ in range(200)] for w in s.WORLDS},
        "late": {k: [{"normal": [0] * 4 + [679]} for _ in range(81)] for k in ("m7", "n5")},
    }
    if change:
        change(now, late)
    return s.grade("local5", now, late, old)


@pytest.mark.parametrize("idx", [0, 74, 199])
@pytest.mark.parametrize("world", s.WORLDS)
def test_average_cannot_hide_one_lost_batch(idx, world):
    def loss(now, _):
        now[world][idx][3] = 399

    g = sample(loss)
    assert g["margins"][world]["K48"] == [198, -1, 1, e.ORDERS[idx]]
    assert not g["joint"] and g["families"] == 0


@pytest.mark.parametrize("j", [0, 37, 80])
def test_no_trade_between_delay_and_clean(j):
    assert sample()["joint"]

    def lost(_, rows):
        rows[j]["normal"][4] -= 1

    def late(_, rows):
        rows[j]["stages"] = [1, 0, 0, 1]

    assert sample(lost)["clean_lower"] == 1
    assert not sample(lost)["joint"]
    assert sample(late)["families"] == 1
    assert not sample(late)["joint"]


def test_width_tie_break_and_paired_order():
    assert midpoint([[-2, -1], [2, 3]]) == -1.5
    assert tuple(audit.POLICIES) == e.KEYS
    assert tuple(e.ORDERS) == tuple(audit.STARTS)
    assert len(set(e.ORDERS)) == 200


@pytest.mark.parametrize("workers", [0, 9, -1])
def test_invalid_parallelism(workers):
    with pytest.raises(RuntimeError, match="contract"):
        e.scope(workers)
