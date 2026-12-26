"""Check counterexamples and clocks with the two approaches independent."""

import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_settlement_order as other
import settlement_order_scores as study


def measure(gains):
    return study.grade(gains, hashlib.sha256())


def test_first_disagreement_can_be_a_same_label_swap():
    # Both swapped rows have the same class. Only their forecasts differ.
    y = [i % 2 for i in range(16)]
    y[15], y[14] = y[14], y[15]
    assert y[0] == y[15] and sum(y) == 8
    home = y.copy()
    choice = y.copy()
    choice[0] ^= 1
    for t in (5, 10, 15):
        home[t] ^= 1

    def score():
        return measure([int(h != z) - int(p != z) for h, p, z in zip(home, choice, y, strict=True)])

    assert score()[:5] == [2, -1, 2, -1, 2]
    for seq in (choice, home):
        seq[0], seq[15] = seq[15], seq[0]
    assert score()[:5] == [2, 2, 2, 2, 2]


def test_no_loss_and_no_ranking_change_yet_speed_matters():
    close = [1, 1, 1] + [0] * 8
    spaced = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    assert measure(close)[:5] == [3, 1, 1, 3, 3]
    assert measure(spaced)[:5] == [3, 3, 3, 3, 3]


def test_removing_only_one_restriction_misses_the_effect():
    row = measure([-1, 1])
    assert row[:5] == [0, -1, -1, -1, 0]
    assert row[15] == 1


def test_refunding_a_loss_can_violate_the_original_floor():
    row = measure([-1, 0, 0, 0, 0, -1])
    assert row[1:5] == [-1, -2, -1, -2] and row[11:13] == [1, 1]


@pytest.mark.parametrize("size", range(9))
def test_every_short_ledger(size):
    for gains in product((0, 1, -1), repeat=size):
        diff = sum(int(v != 0) << i for i, v in enumerate(gains))
        wrong = sum(int(v > 0) << i for i, v in enumerate(gains))
        a = hashlib.sha256()
        b = hashlib.sha256()
        assert study.grade(gains, a) == other.simulate(diff, wrong, size, b)
        assert a.digest() == b.digest()


@pytest.mark.parametrize("j", range(24))
def test_late_information_cannot_move_an_earlier_proposal(j):
    y = [0] * 16 + [1] * 16
    opts = [[0] * 32, [1] * 32, y.copy()]

    def run(y):
        return study.predictions(y, opts, opts[0])[0]

    first = run(y)
    y[j] ^= 1
    changed = run(y)
    end = max(0, j + 5 - 20)
    assert all(x[:end] == z[:end] for x, z in zip(first, changed, strict=True))


def test_class_coverage_uses_sixteen_not_twenty():
    y = [0] * 16 + [1] * 6
    options = [[0] * 22, [1] * 22]
    rows, miss = study.predictions(y, options, options[0])
    assert miss == 1 and rows[1] == [0, 0] and rows[3] == [1, 0] and rows[4] == [1, 0]


def test_class_weights_require_at_least_three():
    y = [0] * 8 + [1] * 13
    h = y.copy()
    for k in (2, 3):
        d = [a ^ int(i < k or i == 20) for i, a in enumerate(y)]
        rows, _ = study.predictions(y, [d, h], h)
        assert rows[4] == [int(k == 3)]


def test_faster_settlement_is_only_a_control():
    data = json.loads((study.ROOT / "research/evidence/settlement-order.json").read_bytes())
    assert data["protocol"] == study.PLAN
    for key, passed in (("native/all", 11), ("native/unique", 10), ("dual64/all", 12)):
        rows = [v["groups"][key][1] for v in data["cells"].values()]
        assert sum(v["base"][2] + v["scores"][1][3] >= v["base"][3] for v in rows) == passed
    original = data["totals"]["native/all"][1]
    assert original["scores"][1][:5] == [-74, 1208, 674, 4930, 4225]
    assert original["base"][4:6] == [1678, 944]
