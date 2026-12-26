"""Recover the three roles independently and keep changing query sets explicit."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_conflict_roles as audit
import conflict_roles_scores as score
from conflict_roles_eval import CUBE, MAIN, variant


@pytest.mark.parametrize("k", CUBE)
def test_recover_every_corner(k):
    counts = {name: [int(name == k), -int(name == k)] for name in CUBE}
    report = score.factorial(counts)
    assert report == audit.differences(counts)
    assert len(report["edges"]) == 12
    sign = dict(zip("WIS", [-1 if b == "L" else 1 for b in k], strict=True))
    for term, nums in report["effects"].items():
        expected = np.prod([sign[c] for c in term])
        assert nums == [expected, -expected]
    assert sum(v != [0, 0] for v in report["edges"].values()) == 3


@pytest.mark.parametrize("axis", ["W", "I", "S", "IS", "WS", "WI", "WIS"])
def test_factor_contrast_has_denominator_four(axis):
    rows = {key: [3 + 2 * int(sum(key["WIS".index(c)] == "L" for c in axis) % 2 == 0)] for key in CUBE}
    table = score.factorial(rows)
    assert table["effects"][axis] == [8]
    assert sum(abs(v[0]) for v in table["effects"].values()) == 8


def test_partial_table_cannot_be_graded():
    with pytest.raises(RuntimeError):
        score.factorial({k: [0] for k in CUBE if k != MAIN})


@pytest.mark.parametrize("seed", [9, 81, 341, 992])
def test_changing_query_addresses(seed):
    rng = np.random.default_rng(seed)
    matrices = {}
    panels = {}
    hist = {}
    for key in CUBE:
        matrix = rng.integers(0, 681, (6, 32, 3))
        matrix[:, :, 1] %= 2
        matrix[rng.random((6, 32)) < 0.22] = -1
        matrices[key] = matrix
        rows = {
            (i, j): [int(b), int(a), 0, int(c)]
            for i, item in enumerate(matrix)
            for j, (a, b, c) in enumerate(item)
            if a >= 0
        }
        hist[key] = rows
        panels[key] = dict(
            clean=[6, 13, 0, 0, 14],
            fault=[len(rows)],
            rows=[dict(failed=int(np.any(v[:, 1] == 1))) for v in matrix],
        )
    assert score.matching(matrices, panels) == audit.address_counts(hist, panels)
    panels[MAIN]["fault"][0] += 1
    with pytest.raises(RuntimeError, match="denominator"):
        score.matching(matrices, panels)


def test_all_sites_changed_is_not_a_repair():
    a = np.array([[90, 1, 40], [-1, -1, -1]])
    b = a[::-1]
    assert score.compare(a, b) == [0, 0, 0, 1, 1, 1, 1, 0, 0]


@pytest.mark.parametrize("direction", [-1, 1])
def test_sign_of_one_matched_address(direction):
    a = np.array([[5, 1, 9], [6, 1, 11]])
    b = np.array([[6, 0, 7], [6, 1, 10]])
    assert score.compare(*(a, b)[::direction]) == [
        2,
        int(direction == 1),
        int(direction == -1),
        0,
        0,
        0,
        0,
        direction,
        -3 * direction,
    ]


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("key", ["K48", "K96"])
def test_additional_comparator_does_not_replace_primary(phase, key):
    margins = {k: {"batch": {"K48": [0, 0, 0, 1], "K96": [0, 0, 0, 1]}} for k in CUBE}
    panels = {f"{k}/{p}": dict(passed=True, failed=0) for k in CUBE for p in range(4)}
    margins[MAIN]["batch"][key] = [999, -1, 1, 1]
    panels[f"LHH/{phase}"] = dict(passed=False, failed=1)
    gates = score.gates(margins, panels)
    assert gates == audit.evaluate(margins, panels)
    assert gates["primary"] == (key == "K96")
    assert not gates["arms"][MAIN]["strong"]
    assert "LHH" not in gates["passing"]


def test_separate_roles_do_not_change_the_wire():
    assert len({variant(k)[0] for k in CUBE}) == 8
    assert len({variant(k)[1] for k in CUBE}) == 1
    assert len({variant(k)[2] for k in CUBE}) == 2
    for k in CUBE:
        assert variant(k)[2] == variant(k[2] * 3)[2]
    with pytest.raises(RuntimeError):
        variant("HLX")
