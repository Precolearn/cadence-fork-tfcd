"""Separate stopping before and after the switch, even on the last possible decision."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import advice_timing_scores as study
import check_advice_timing as audit
from cascade_order_scores import Transfer


def charge(h, q):
    cash = 0
    result = []
    for x, y in zip(h, q, strict=True):
        choice = x if cash < 0 else y
        cash += choice - x
        result.append(choice)
    return result


def replay(h, r, p, on=True):
    paid = charge(h, p)
    state = Transfer()
    issued = []
    for x, y, z in zip(h, r, paid, strict=True):
        if on:
            issued.append(state.step(1, x, y, z))
            state.settle(1)
        else:
            issued.append(y)
    return on, paid, p, issued


def row(seq, on=(True, True)):
    h, r, p, g = [list(map(int, v)) for v in zip(*seq.split(), strict=True)]
    r = charge(h, r)
    left = replay(h, r, p, on[0])
    right = replay(h, r, g, on[1])
    result = study.decompose(h, r, left, right)
    matrix = np.array([h, r, *left[1:], *right[1:]])
    assert result == audit.person(matrix, on)
    cells = dict(zip(study.FIELDS, result, strict=True))
    assert cells["time2"] + cells["offer2"] == 2 * (cells["net"] - cells["entry"])
    assert sum(cells[k] for k in study.BOOK) == cells["net"] - cells["entry"]
    return cells


@pytest.mark.parametrize(
    ("seq", "net", "timing", "advice", "interaction"),
    [
        ("0001 0011", -1, -2, 0, 0),
        ("0011 0001", -1, 0, -2, 0),
        ("0001 0010", 0, -1, 1, -1),
        ("0001 0001 0101", -1, 0, -2, 2),
    ],
)
def test_mechanisms(seq, net, timing, advice, interaction):
    v = row(seq)
    assert [v[k] for k in ("net", "time2", "offer2", "interaction")] == [net, timing, advice, interaction]


def test_tie_of_switch_and_home_floor_stops_without_handoff():
    assert study.crossing([1, 0], [0, 0], [1, 1]) is None
    v = row("1010 0010")
    assert v["p_none"] == 1 and v["p_live"] == 0 and v["p_stopped"] == 1


def test_protection_during_trigger_can_change_issue():
    h = [1, 0, 0, 0]
    r = [1, 0, 0, 0]
    q = [0, 1, 1, 1]
    assert study.crossing(h, r, q) == 3
    assert study.crossing(h, r, charge(h, q)) is None
    assert replay(h, r, q)[-1] == r


def test_off_diagonal_must_not_reuse_individual_stop():
    a = row("0101 1001 0010")
    assert a["gp"] - a["paid_gp"] == 1 and a["moved_gp"] == 1


def test_own_stop_can_disguise_equal_advice():
    a = row("0011 1001 0011")
    assert a["cut_p"] == -1 and a["after"] == -1


@pytest.mark.parametrize(
    ("seq", "group"),
    [
        ("0011", "last"),
        ("0011 0000", "unchanged"),
        ("0011 0011 0100", "offset"),
        ("0011 0011", "up"),
        ("0011 0100", "down"),
        ("0000 0000", "none"),
    ],
)
def test_zero_is_not_one_case(seq, group):
    a = row(seq)
    assert a["p_" + group] == 1
    assert sum(a["p_" + k] for k in study.COUNTS[:6]) == 1


@pytest.mark.parametrize("pair", [(False, False), (False, True), (True, False)])
def test_no_invalid_cross_cell(pair):
    a = row("0011 0011", pair)
    assert a["net"] == a["entry"] == int(pair[0]) - int(pair[1])
    assert all(a[k] == 0 for k in ("pp", "pg", "gp", "gg", "time2", "offer2", "interaction"))


def test_directional_identity_for_each_binary_history_through_four():
    for n in range(1, 5):
        for bits in itertools.product((0, 1), repeat=3 * n):
            h, q, z = [list(bits[j::3]) for j in range(3)]
            r = charge(h, q)
            _, paid, raw, actual = replay(h, r, z)
            hand = study.crossing(h, r, paid)
            assert study.schedule(h, r, hand, raw)[0] == actual
            if hand is not None:
                assert sum(paid[:hand]) - sum(r[:hand]) == 1
                assert sum(r[:hand]) >= sum(h[:hand])


def test_corrupted_diagonal_is_rejected():
    with pytest.raises(RuntimeError, match="diagonal"):
        study.decompose([0], [0], (True, [0], [0], [1]), (True, [0], [0], [0]))
