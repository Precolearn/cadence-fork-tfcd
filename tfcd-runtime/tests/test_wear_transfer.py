"""Device holdout tests for disjoint draws, causal votes and non-vacuous return coverage."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_wear_transfer as audit
import wear_transfer_eval as build
import wear_transfer_scores as measure


def bank():
    p = np.repeat(np.arange(1600, 1651), 60)
    y = np.arange(len(p)) % 2
    x = np.arange(4 * len(p)).reshape(len(p), 4)
    use = np.ones(len(p), bool)
    use[np.flatnonzero(p == 1629)[30:]] = False
    return x, y, p, use


def test_same_thirty_and_no_repeated_half_or_test_rows():
    raw = bank()
    a = build.split(raw)
    b = list(audit.separate(raw))
    assert not set(a[0][2]) & set(a[1][2])
    for expected, actual in zip(b, a, strict=True):
        for u, v in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(u, v)
        assert max(actual[2]) <= 30
    assert sum(a[0][2] == 30) == 30
    assert set(a[0][2]) | set(a[1][2]) == set(range(1, 31))


def test_missing_posture_or_person_cannot_be_replaced():
    raw = bank()
    raw[-1][:60] = False
    with pytest.raises(RuntimeError, match="missing"):
        build.split(raw)
    with pytest.raises(ValueError, match="population"):
        list(audit.separate(raw))
    x, y, p, use = bank()
    with pytest.raises(RuntimeError, match="sparse"):
        build.split((x, np.zeros_like(y), p, use))


def record(t, p, key=3, truth=1, *, world=3, phase=1, rep=9, initial=0):
    return bytes(
        [
            0,
            1 - p % 2,
            rep,
            0,
            initial,
            world,
            phase,
            t // 256,
            t % 256,
            p,
            truth,
            key & 1,
            0,
            1,
            (key >> 1) & 1,
            (key >> 2) & 1,
            0,
            8,
            9 if key & 8 else 8,
        ]
    )


def check(lines):
    values = measure.summary(np.frombuffer(b"".join(lines), dtype="u1").reshape(-1, 19))
    assert values == audit.analyze(lines)
    return values


@pytest.mark.parametrize("key", range(16))
def test_every_eligibility_pattern_and_unrepresented_people(key):
    result = check([record(100, 1, key)])
    included = (key & 7).bit_count() >= 2 or key & 9 == 9
    slices = result["returns"]
    assert slices["people"][0][:3] == [1, int(included), int(included)]
    assert len(slices["impossible"]) == 32 - int(included)
    assert not slices["covered"] and not result["passed"]


def test_a_score_earned_by_someone_else_can_pay_for_a_personal_loss():
    values = check([record(60, 1), record(61, 3, truth=0)])
    assert values["returns"]["people"][2][3:] == [-1, -1, -1]
    assert values["returns"]["people"][0][3:] == [1, 0, 0]
    assert values["comparison"]["methods"]["am"]["risk"]["stream"]["prefix"] == 0


def test_each_path_can_have_its_own_error_but_a_batch_has_only_one():
    r = check([record(60, 1, rep=9), record(60, 1, rep=10)])
    assert r["returns"]["people"][0] == [2, 2, 2, 2, 1, 0]


def test_all_cells_can_have_votes_but_no_aligned_winner():
    rows = [
        record(60 + p, p, phase=2, rep=9 + 3 * j, initial=k)
        for j in range(8)
        for k in range(2)
        for side in (1, 2)
        for p in range(side, 31, 2)
    ]
    r = check(rows)
    assert r["returns"]["covered"]
    assert r["returns"]["impossible"] == list(range(32))
    assert not r["passed"]


@pytest.mark.parametrize("world", range(3))
def test_fixed_fault_and_permanent_are_not_return_support(world):
    out = check([record(60, 1, world=world, phase=0)])
    assert not any(map(sum, out["returns"]["cells"]))
    assert not any(map(sum, out["returns"]["people"]))


@pytest.mark.parametrize("rep", [8, 33])
def test_wrong_draw_must_be_rejected(rep):
    with pytest.raises(RuntimeError, match="trial"):
        check([record(60, 1, rep=rep)])
