"""Exercise the exact reporting clock, small finite controls and action attribution."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import json
from fractions import Fraction
from itertools import combinations

import shared_alert_scores as s
from check_shared_alert import chance, total, window
from check_shared_alert_replay import neighbors
from shared_alert_eval import BASE, KEYS, program


@pytest.mark.parametrize("key", KEYS)
def test_ablation_never_changes_the_learning_path(key):
    from shared_alert_eval import HOOK, OBSERVE
    from write_reasons_eval import variant

    a, c = program(key)
    expected, control, _ = variant(key)
    assert c == control and a.removesuffix(HOOK).replace(OBSERVE, "") == expected
    assert a.index("let ring=self.votes(") < a.index("fn feedback(")


@pytest.mark.parametrize("i", [0, 1, 4, 119, 667, 674, 675, 676, 679])
def test_arrival_after_action_and_window_expiry(i):
    flags = np.arange(680) == i
    steps = list(range(min(i + 5, 680), min(i + 13, 680)))
    assert np.flatnonzero(s.recent(flags)).tolist() == steps
    assert [t for t in range(680) if i in window({i}, t)] == steps


@pytest.mark.parametrize("size", range(10))
def test_offline_thinning_exact_for_all_small_populations(size):
    for kept in range(size + 1):
        selections = list(combinations(range(size), kept))
        for wrong in range(min(size, 8) + 1):
            count = sum(sum(v < wrong for v in group) >= 2 for group in selections)
            expected = Fraction(count, len(selections))
            assert chance(size, kept, wrong) == expected
            assert s.thin(size, kept, wrong) == float(expected)


def test_two_back_to_back_errors_do_not_see_themselves():
    alerts = s.recent(np.isin(np.arange(680), [8, 9])) >= 2
    assert np.flatnonzero(alerts).tolist() == list(range(14, 21))


def test_cold_history_and_false_write_are_rejected():
    y = np.zeros(680, bool)
    tape = np.zeros((7, 680), bool)
    tape[[1, 3, 5, 6], :2] = True
    labels = np.zeros((7, 680), bool)
    labels[-1, 6:] = True
    assert s.read_history(tape, labels, y, -1)[2].sum() == 2
    labels[1, 5] = True
    with pytest.raises(RuntimeError, match="cold"):
        s.read_history(tape, labels, y, -1)
    labels[1, 5] = False
    tape[4, 0] = True
    with pytest.raises(RuntimeError, match="matched"):
        s.read_history(tape, labels, y, -1)


def test_duplicate_replays_do_not_change_denominator():
    row = bytes(1278)
    with pytest.raises(RuntimeError, match="record width"):
        s.unpack(row + row)
    for j in [1, 128]:
        with pytest.raises(RuntimeError, match="issued"):
            s.unpack(row[:-1] + bytes([j]))


def test_each_distinct_pair_is_counted_once():
    labels = np.array([[0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 0, 1]], bool)
    assert s.split(np.ones(4, bool), np.array([0, 1, 0, 1], bool), labels) == [
        [1, 0],
        [0, 1],
        [1, 0],
        [0, 1],
    ]


def test_tied_neighbors_preserve_storage_order_and_sign():
    w = np.zeros(22, "<u8")
    w[0] = 4
    cells = w[2:].reshape(4, 5)
    cells[:, :4].view("<f8")[:, 0] = 1.0
    cells[:, 4] = [0, 1, 3, 4]
    out = neighbors(w, 0, 24, np.array([[1.0, 0, 0, 0], [0.7, 0, 0, 0]]))
    assert np.allclose(out, [[0, -1], [0, 0]])


def test_known_exposure_and_hidden_failure():
    book = json.loads((BASE.parent / "shared-alert.json").read_bytes())
    assert sum(len(rows) * 680 for rows in book["rows"].values()) == 167280
    for name, rows in book["rows"].items():
        assert len(rows) == 82 and total(rows[:81]) == book["normal"][name]
        assert total(rows[81:]) == book["stress"][name]
    r = book["normal"]["m7"]
    assert r["counts"] == [[51622, 3458], [17969, 1740], [17964, 680], [33653, 1718], [5, 1060]]
    assert r["trades"][0][:2] == [[0, 11], [9326, 5]]
    assert r["alerts"][0]["trades"][:2] == [[0, 1], [2821, 5]]
    assert r["alerts"][0]["harmed"] == [0, 81]
    assert r["worth_testing"] and not book["stress"]["m7"]["worth_testing"]
