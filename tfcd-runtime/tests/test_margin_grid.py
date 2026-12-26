"""Lock the strict and inclusive endpoints and reject gains that hide a failing order."""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_margin_grid as audit
import check_margin_immediate as check_now
import margin_grid_eval as grid
import margin_grid_immediate as now
import margin_grid_scores as study
from bank_count_build import layout


def sealed(key, fast, slow, vote, a, hit):
    gate = 9 + 4 + 512 + 8 + 2 * (2 + 5 * 96) + 122
    state = np.zeros(gate + 29, dtype="<u8")
    state[:2] = 0x5446434400050002, 18
    state[5] = a
    state[-1] = 17
    v = state.view("<f8")
    point = np.arange(4, dtype=float)
    v[gate + 4 : gate + 6] = fast, slow
    v[-7:-3] = point
    v[-3 + a] = -vote if hit else vote
    return audit.classify(state.tobytes(), key, point, 17, a, hit)


@pytest.mark.parametrize("key", grid.NAMES)
@pytest.mark.parametrize("action", [0, 1])
def test_exact_boundary_for_each_action(key, action):
    x = float(check_now.parameters(key)[0])
    up = np.nextafter(x, np.inf)
    for hit in (True, False):
        assert sealed(key, 1.1, 0.03, x, action, hit) == 0
        assert sealed(key, 1.1, 0.03, up, action, hit) == 4
        assert sealed(key, np.nextafter(1.1, 0), 0.03, up, action, hit) == 3
        assert sealed(key, 1.01, 0.03, up, action, hit) == 3
        assert sealed(key, np.nextafter(1.01, 0), 0.03, up, action, hit) == 2
        assert sealed(key, 1.01, np.nextafter(0.03, 0), 0.2, action, hit) == 0
        assert sealed(key, 0.85, np.nextafter(0.03, 0), np.nextafter(0.2, 1), action, hit) == 1


@pytest.mark.parametrize("key", grid.NAMES)
def test_only_the_two_cuts_change(key):
    code, control, probe = grid.source(key)
    base, other = layout("A2x96")
    m, f = check_now.parameters(key)
    assert other == control and f"else {{{m}}}" in probe
    assert code == base.replace(
        "else { 1.0 };\n        let wrong", "else { " + m + " };\n        let wrong"
    ).replace("self.fast >= 1.1", "self.fast >= " + f)


def table():
    row = dict(
        arm={k: [21] for k in grid.NAMES}, base={"K48": 20, "K96": 21}, paired=[[20, 21, 5, *([21] * 10)]]
    )
    cells = {
        str(t): {k: copy.deepcopy(row) for k in ("fixed", "reversing")}
        for t in (*now.OLD, *now.FRESH, *now.UNSEEN)
    }
    states = {
        f"{k}/{p}": dict(passed=True, rows=[dict(sustained=4, loss=0)])
        for k in grid.NAMES
        for p in range(4)
    }
    return dict(cells=cells, order=[*now.CONTROLS, *grid.NAMES]), states


def verdict(data, states):
    expected = study.gates(data, states)
    assert expected == audit.decision(data, states)
    return expected


def test_a_single_bad_new_order_blocks_even_a_large_aggregate():
    assert set(grid.NAMES) == {f"{n}/{f}" for n in range(2, 11, 2) for f in (101, 110)}
    data, states = table()
    yes = verdict(data, states)
    assert yes["primary"] and len(yes["interior"]) == 6
    assert "2/101" not in yes["interior"] and "10/110" not in yes["interior"]
    test = data["cells"][str(now.UNSEEN[-1])]["reversing"]
    for value in (20, 19):
        test["arm"][grid.MAIN] = [value]
        test["paired"][0][3] = value
        out = verdict(data, states)
        assert out["primary"] == (value == 20)
        arm = out["arms"][grid.MAIN]
        assert not arm["strong"] and arm["margins"]["K48"][-1] == [
            31 + value - 20,
            value - 20,
            int(value < 20),
        ]


@pytest.mark.parametrize("field", ["sustained", "loss"])
def test_both_neighbors_are_required_for_interior(field):
    data, states = table()
    for key in ("4/101", "8/101"):
        for state in (states[key + "/1"], states[key + "/3"]):
            state["rows"][0][field] = 3 if field == "sustained" else 1
            state["passed"] = False
        out = verdict(data, states)
        assert out["primary"] and grid.MAIN not in out["interior"] and key not in out["passing"]


def test_pairing_keeps_old_and_new_only_faults_outside_the_improved_count():
    def trace(sites, values):
        return (
            np.array(sites),
            np.array(values, bool),
            np.full(3, 620),
            np.zeros((3, 680), bool),
            np.full(3, 680),
        )

    old = trace([-1, 7, 8], [True, False, False])
    fresh = trace([-1, 8, 9], [True, True, False])
    assert study.pair(old, fresh) == [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
