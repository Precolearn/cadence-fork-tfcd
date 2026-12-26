"""Run the receipt clock at the last useful ballot, test cost bounds and reject incomplete classes."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from hashlib import sha256
from io import BytesIO

from check_resolve_split import ballots, finite, timeline
from resolve_split_scores import add, empty, overhead, prices, report, split_records
from shifted_delay_eval import COUNT_FIELD, PATCH, cut_code, flips, positions


def test_all_short_conditional_faults():
    assert finite() == 4056


@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize("truth", [False, True])
def test_two_bad_reports_on_same_action(k, truth):
    faults = [(0, j) for j in range(3) if j != k]
    assert ballots([truth, not truth], faults, True) == (0, [truth, not truth])
    assert ballots([truth, not truth], faults, False) == (0, [None, not truth])
    assert ballots([truth, not truth], [(0, 1), (1, k)], True) == (0, [truth, not truth])


def test_no_invented_followup():
    with pytest.raises(ValueError, match="nonexistent"):
        ballots([False, True], [(0, 3)], True)
    with pytest.raises(ValueError, match="nonexistent"):
        ballots([False, True], [(0, 1), (1, 3)], True)
    with pytest.raises(ValueError, match="nonexistent"):
        ballots([False, True], [(0, 2), (0, 4)], False)


@pytest.mark.parametrize("name", ["wait", "alert", "drop", "ignore"])
@pytest.mark.parametrize("j", [0, 671, 672, 675, 676, 679])
def test_horizon(name, j):
    v, w = prices(name, np.array([[j]]), np.array([[237]]), np.array([[1]]))
    assert v.item() == 708 + 2 * int(j + 8 < 680 and name in ("wait", "alert"))
    assert w.item() == 711 + 2 * int(j + 4 < 680 and name in ("wait", "alert"))


def test_deadline_precedes_application():
    q = np.zeros((1, 8, 680), bool)
    q[0, 1, :64] = True
    q[0, 1, 64::4] = True
    q[0, 3, :676] = q[0, 1, :676]
    q[0, 5, 4:] = q[0, 3, :676]
    q[0, 5, 4:8] = False
    q[0, 7, 8] = True
    zero = np.zeros(680, bool)
    timeline(q, np.array([0]), "wait", 0, zero)
    tail, peak = overhead(q, 1, [])
    assert (tail.item(), peak.item()) == (1, 5)
    q[0, 7, 8] = False
    q[0, 6, 8] = True
    with pytest.raises(ValueError, match="write times"):
        timeline(q, np.array([0]), "wait", 0, zero)
    with pytest.raises(RuntimeError, match="write counts"):
        overhead(q, 1, [])


def test_price_failure_is_distinct_from_control():
    s = empty()
    data = np.array([[680, 680]])
    row = np.array([[[42, 22, 21, 20], [42, 22, 21, 20]]])
    slip = np.zeros_like(row, bool)
    slip[0, 0, 0] = True
    add(
        s["wait"],
        "wait",
        6,
        np.array([13, 14]),
        np.array([165]),
        row,
        slip,
        data,
        np.array([[235, 239]]),
        np.array([[1, 1]]),
        np.array([[1, 3]]),
        235,
        1,
        680,
    )
    out = report(s)["wait"]
    assert out["failed_layouts"] == [1, 1, 2]
    assert not out["passed"]
    assert out["totals"]["late"] == 0 and out["totals"]["slips"] == 1
    assert out["peaks"]["excess"] == 11 and out["peaks"]["excess_full"] == 14
    assert out["examples"]["excess"][-2:] == [716, 3]


def test_mandatory_branch_reconstruction():
    keys = np.array([0, 512])
    codes = cut_code(flips(positions()))
    rows = np.zeros((2, 8, 680), dtype="u1")
    rows[1, 1, 160] = 1
    bits = np.packbits(rows, bitorder="little").tobytes()
    update = PATCH.pack(1, 512) + bits[680:]

    def check(n, b):
        return split_records(BytesIO(COUNT_FIELD.pack(n) + b), sha256(), keys, codes, bits)

    assert check(1, update)[0][1].tolist() == [1]
    with pytest.raises(RuntimeError, match="missing class"):
        check(0, b"")
    with pytest.raises(RuntimeError, match="patch order"):
        check(2, update * 2)
    with pytest.raises(RuntimeError, match="short patch"):
        check(1, update[:-1])
    with pytest.raises(RuntimeError, match="patch collision"):
        check(1, PATCH.pack(1, 512) + bits[:680])
