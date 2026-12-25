"""Holdout, eligibility and mixture checks for all 16 locally visible agreement states."""

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import borrow_table_eval as study
import check_borrow_table as alternate
from check_borrow_bound import cases, certificate


def histories(reps=range(9, 33)):
    rows = []
    rng = np.random.default_rng(23991)
    for side in (0, 1):
        for rep in reps:
            for start in (0, 1):
                for world in range(4):
                    for code in range(16):
                        c = int(rng.integers(2))
                        y = int(rng.integers(2))
                        person = int(rng.integers(15)) * 2 + 1 + side
                        decisions = [c if code & mask else 1 - c for mask in (1, 2, 4)]
                        a, m, k = decisions
                        rows.append(
                            [
                                0,
                                side,
                                rep,
                                0,
                                start,
                                world,
                                code % 3,
                                0,
                                80 + code,
                                person,
                                y,
                                a,
                                1 - c,
                                c,
                                m,
                                k,
                                0,
                                8,
                                9 if code & 8 else 8,
                            ]
                        )
    return np.array(rows, dtype="u1")


@pytest.mark.parametrize("excluded", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17])
def test_key_cannot_see_identity_time_or_label(excluded):
    sample = histories([9])[:16]
    assert study.keys(sample).tolist() == list(range(16))
    sample[:, excluded] ^= 1
    assert study.keys(sample).tolist() == list(range(16))


def test_independent_gray_traversal_and_elimination():
    rows = histories()
    data = study.collect(rows)
    ref = alternate.counts([bytes(r) for r in rows])
    totals, advantages, den, stamp = study.enumerate_tables(data)
    values, weights, common, sign = alternate.gray(*ref)
    assert stamp == sign and advantages == weights and common == den
    assert np.array_equal(totals[:, 2], values[:, 160:190].sum(1))
    assert study.necessary(*data[:2]) == alternate.necessary(ref[0])
    for name, mask in study.CONTROLS.items():
        a, h, c, m, k = rows[:, 11:16].T
        active = {
            "H": np.zeros(len(rows), bool),
            "CH": c != h,
            "actor": a == c,
            "donor": m == c,
            "local48": k == c,
            "direction": rows[:, 18] > 8,
        }[name]
        assert np.array_equal((mask >> study.keys(rows)) & 1, active)
        borrowed = active & (rows[:, 5] == 3)
        used = int(borrowed.sum())
        d = np.where(c == rows[:, 10], 1, -1)
        assert totals[mask, 2:4].tolist() == [d[borrowed].sum(), used]
        if name == "actor":
            dispute = rows[:, 5] == 3
            assert totals[mask, 2] == int((a[dispute] == rows[dispute, 10]).sum()) - int(
                (h[dispute] == rows[dispute, 10]).sum()
            )
    assert advantages[0] == advantages[-1] == 0


def test_selection_uses_only_the_first_permutations():
    rows = histories([10, 33, 57])
    before = study.locked(rows)
    rows[rows[:, 2] > 32, 10] ^= 1
    assert study.locked(rows) == before


def test_ranking_prefers_protected_people_then_gain_then_smaller_exposure_and_mask():
    totals = np.zeros((65536, 7), int)
    totals[:6, :4] = [
        [29, 30, 100, 3],
        [30, 0, 1, 2],
        [30, 1, 0, 6],
        [30, 1, 1, 4],
        [30, 1, 1, 2],
        [30, 1, 1, 2],
    ]
    assert study.rank(totals) == 4


def test_joint_filters_and_controls_are_strict():
    groups = np.zeros((32, 5, 16), int)
    groups[:, 3, 0] = 1
    groups[:, 4, 0] = 1
    groups[0, 1, 1] = -1
    persons = np.zeros((30, 16), int)
    persons[0, 0] = 32
    persons[2, 2] = -1
    persons[3, 2] = 1
    assigned = np.zeros(16, int)
    assigned[:3] = [32, 0, 2]
    delta = [Fraction() for _ in range(16)]
    delta[0] = Fraction(1, 17)
    delta[2] = -delta[0]
    result, feasible = study.report((groups, persons, assigned, delta), 1)
    assert result["all"]["counts"] == [65536, 16384, 8192, 8192, 8192]
    assert result["coarse"]["counts"] == [256, 64, 32, 32, 32]
    assert result["passed"] and result["controls"]["frozen"]["above"] == [1, 17]
    assert all(mask % 8 == 1 for mask in feasible)


def test_reverse_multipliers_exclude_only_forced_states():
    matrix = np.zeros((158, 16), int)
    matrix[0, 0] = -1
    matrix[1, :2] = [15, -2]
    matrix[2, 1:3] = [4, -1]
    matrix[3, 3:5] = [1, -1]
    full = np.zeros((32, 5, 16), int)
    full[:, :4] = matrix[:128].reshape(32, 4, 16)
    evidence = study.necessary(full, matrix[128:])
    proof = certificate(matrix.tolist(), evidence["eliminated"])
    assert proof["excluded"] == [0, 1, 2] and max(proof["combined"]) == 0
    assert len(cases(proof, evidence["eliminated"])) == 18
    assert proof["upper"] == 1
    with pytest.raises(ValueError, match="ceiling"):
        cases({**proof, "upper": 0}, evidence["eliminated"])
    for i in range(16):
        assert proof["combined"][i] == sum(w * v[i] for _, w, v in proof["rows"])
    with pytest.raises(ValueError, match="loss"):
        certificate(matrix.tolist(), [[3, [3]]])
