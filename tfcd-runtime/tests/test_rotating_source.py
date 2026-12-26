"""Audit the pair design and the two independent ways of computing alignment gains."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_rotating_source as verify
import rotating_source_draw as sampler
import rotating_source_scores as study


def sample():
    people = np.repeat(np.arange(1, 31), 88)
    grouped = np.isin(people, [2, 4, 9, 10, 12, 13, 18, 20, 24])
    target = np.tile(np.repeat([0, 1], 44), 30)
    arrays = (np.zeros((len(people), 4)), target, people)
    return [tuple(item[key] for item in arrays) for key in (~grouped, grouped)]


def test_role_coverage_and_source_swap():
    streams = sample()
    order = sampler.seating(streams[0][-1], streams[1][-1])
    table, hist, mix = sampler.panel(order)
    assert verify.layout(streams) == (order, table, [list(e) for e in hist], [list(e) for e in mix])
    assert sum(n for _, n in hist) == 5220
    assert sum(k * n for k, n in hist) == 30 * 6 * 81
    assert sum(k * n for k, n in mix) == 9 * 27
    for j in range(0, 30, 10):
        for p in order:
            assert [sum(p in z[c] for z in table[j : j + 10]) for c in range(4)] == [3, 3, 3, 1]


@pytest.mark.parametrize("fold", range(30))
def test_role_replay(fold):
    streams = sample()
    ids, groups, *_ = verify.layout(streams)
    combined = [np.concatenate(chunk) for chunk in zip(*streams, strict=True)]
    role = sampler.roles(ids, fold)
    assert role == groups[fold]
    check = verify.reconstruct((combined, combined), fold, role[:3], verify.ORIGIN)
    for i, (ix, held, cut) in enumerate(check):
        order, offers, marks = sampler.sample(combined, role, fold, i)
        assert np.array_equal(ix, order) and marks == cut
        assert set(combined[-1][order]) == set(role[0])
        for r, label in enumerate("UDE"):
            assert np.array_equal(held[label], offers[label])
            assert set(combined[-1][held[label]]) == set(role[r])
            assert not set(held[label]).intersection(ix)


@pytest.mark.parametrize("index", [-1, 30])
def test_reject_invalid_turn(index):
    with pytest.raises(RuntimeError, match="panel"):
        sampler.roles(list(range(30)), index)


def test_reject_repeated_identity():
    with pytest.raises(RuntimeError, match="cohorts"):
        sampler.seating(range(21), range(20, 29))
    with pytest.raises(RuntimeError, match="panel"):
        sampler.roles([0, *range(29)], 0)


def test_interaction_can_be_positive_even_when_labels_lose():
    gain = {"U/RP": 3, "U/G": 7, "D/RP": 5, "D/G": 7, "D/Z": 4, "E/RP": -2, "E/G": 2, "E/Z": 0}
    rows = [dict(arms={k: [v] for k, v in gain.items()})]
    got = study.contrasts(rows)
    assert got == verify.gaps(rows) == {"D": [5, -2, 1, 2, 2], "E": [-2, -4, -2, -5, 0]}


def trial(value):
    people, roles, *_ = verify.layout(sample())
    rows = [{k: [value(i, j, z) for z in range(5)] for j, k in enumerate("DE")} for i in range(30)]
    result = study.aggregate(people, roles, rows)
    assert result == verify.verdict(people, roles, rows)
    assert np.array_equal(
        np.sum(list(result["excluded"].values()), axis=0), 12 * np.asarray(result["total"])
    )
    swapped = [[row[0], row[2], row[1], row[3]] for row in roles]
    mirror = study.aggregate(people, swapped, [dict(D=r["E"], E=r["D"]) for r in rows])
    assert mirror == dict(result, gap=[-x for x in result["gap"]])
    return result


def test_all_criteria_are_strict():
    assert trial(lambda i, j, z: 1 + j)["passed"]
    result = trial(lambda i, j, z: 0 if z == 4 and i < 10 else 2)
    assert not result["passed"] and result["batches"][0][-1] == 0 and min(result["total"]) > 0
    assert min(min(z) for z in result["excluded"].values()) > 0


def test_pooled_positive_need_not_cover_one_missing_person():
    _, rows, *_ = verify.layout(sample())
    result = trial(lambda i, j, z: 2 if 1 in rows[i][0] + rows[i][j + 1] else -1)
    assert min(min(z) for z in result["batches"]) > 0
    assert result["excluded"]["1"] == [-24] * 5 and not result["passed"]


def test_absent_supplier_count_is_detected():
    people, rows, *_ = verify.layout(sample())
    rows[0][0][0] = rows[0][3][0]
    with pytest.raises(RuntimeError, match="omissions"):
        study.aggregate(people, rows, [dict(D=[1] * 5, E=[1] * 5)] * 30)
