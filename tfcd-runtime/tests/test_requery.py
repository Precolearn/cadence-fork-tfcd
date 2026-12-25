"""What a verified repeat can and cannot say about an unannounced change."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_requery import derive, signal
from requery_eval import CASES, monitor, neighbors, questions, simulation, strategies


def run(points, c, m, usual, reply):
    paid, repeated = questions(len(points))
    current = neighbors(points, paid, usual)
    retained = neighbors(points, paid & ~repeated, reply)
    flag = monitor(reply)
    acts, used = strategies(c, m, current, retained, usual, reply, flag)
    return flag, acts, used


def test_next_tick_after_receipt_not_release_and_two_to_clear():
    q = np.zeros(41, dtype=int)
    q[[7, 11, 19]] = 1
    expected = np.zeros_like(q, dtype=bool)
    expected[16:32] = True
    assert np.array_equal(monitor(q), expected)
    assert np.array_equal(signal(q), expected)


@pytest.mark.parametrize("case", CASES)
def test_histories_equal_across_both_implementations_even_with_tied_points_and_bad_votes(case):
    r = np.random.default_rng(24)
    points = r.integers(-1, 2, (67, 4))
    points[:18] = 0
    fixed, c, m = r.integers(2, size=(3, len(points)))
    u = r.random((len(points), 5))
    u[7:25:4, :3] = 0
    u[29:51:2, 1:3] = 0
    y, base, q, cost = simulation(fixed, case, u)
    a, b, d, price, flags, paths = derive(
        fixed, points, case, u[1::2] < 0.01, {"f": {"dual": c, "matched": m}}
    )
    assert np.array_equal(y, a) and np.array_equal(base, b) and np.array_equal(q, d) and price == cost
    f, answers, back = run(points, c, m, base, q)
    assert np.array_equal(f, flags)
    assert np.array_equal(answers, paths["f"][0])
    assert np.array_equal(back, paths["f"][1])


def test_equal_expense_does_not_make_a_single_old_question_represent_the_other():
    y = np.arange(55) % 2
    cases = {k: simulation(y, k, np.ones((len(y), 5))) for k in CASES}
    assert {v[3] for v in cases.values()} == {81}
    whole, other, same = (cases[k] for k in ("whole", "other", "same"))
    assert np.any(y != other[0]) and np.any(y != same[0])
    assert not monitor(other[2]).any()
    assert np.array_equal(monitor(whole[2]), monitor(same[2]))
    assert monitor(whole[2]).any()
    assert np.array_equal(cases["fixed"][2], cases["masked"][2])
    assert not np.array_equal(cases["fixed"][0], cases["masked"][0])
    assert not monitor(cases["stale"][2]).any()
    assert np.array_equal(cases["stale"][1], whole[1])
    assert monitor(cases["bad_first"][2])[16:].all()


def test_reading_later_answers_cannot_retroactively_change_source_choices():
    rng = np.random.default_rng(817)
    x = rng.normal(size=(39, 4))
    c, m, ordinary, repeats = rng.integers(2, size=(4, len(x)))
    baseline = run(x, c, m, ordinary, repeats)
    for t in (1, 3, 7, 11, 21, 35, 37):
        a, b = ordinary.copy(), repeats.copy()
        a[t:] ^= 1
        b[t:] ^= 1
        altered = run(x, c, m, a, b)
        for left, right in zip(baseline, altered, strict=True):
            assert np.array_equal(left[..., : t + 5], right[..., : t + 5])


def test_correcting_a_previously_wrong_shared_answer_does_not_imply_it_expired():
    x = np.zeros((38, 4))
    c = np.ones(len(x), dtype=int)
    m = 1 - c
    q = np.zeros(len(x), dtype=int)
    q[7::4] = 1
    flag, answers, back = run(x, c, m, np.zeros_like(q), q)
    assert flag[16:].all() and not back.any()
    assert np.array_equal(c, answers[5])
    assert not answers[7, 16:].any()
