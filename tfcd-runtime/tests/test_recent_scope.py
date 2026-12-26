"""Boundary and causal tests for cutting, keeping and trimming personal histories."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_recent_scope as c
import recent_scope_scores as s


@pytest.mark.parametrize("length", [1, 2, 3, 4, 5])
def test_fixed_direction_likelihood(length):
    for users in product((1, 2), repeat=length):
        for signal in product((-1, 1), repeat=length):
            mix = 0
            for a, b in product((-1, 1), repeat=2):
                mix += 4 ** sum(sgn == (a if p == 1 else b) for p, sgn in zip(users, signal, strict=True))
            rec = signal.count(1)
            want = 2 * rec > length and 4**rec * 4 > mix
            assert s.consistent(users, signal) == want
            assert c.joint(users, [v > 0 for v in signal]) == want


@pytest.mark.parametrize("p", [-3, -2, -1, 0, 1, 2, 3])
@pytest.mark.parametrize("g", [-9, -8, -7, 0, 7, 8, 9])
def test_exact_vote_limits(p, g):
    assert s.direction(p, g) == int(c.signed(np.array([p]), np.array([g]))[0])
    assert s.direction(p, g) == -s.direction(-p, -g)


@pytest.mark.parametrize("seed", range(5))
def test_prior_decisions_unchanged(seed):
    rng = np.random.default_rng(seed)
    n = 156
    a = rng.integers(2, size=n)
    h = rng.integers(2, size=n)
    ids = rng.integers(8, size=n)
    y = a.copy()
    y[38:59] ^= 1
    y[81:106] ^= 1

    def run(truth):
        enabled, _, ticks, pose = s.monitor(a.tolist(), truth.tolist(), 8)
        assert enabled
        ind = c.plans(a, h, ids, truth, ticks, pose)
        first = s.propose(a.tolist(), h.tolist(), ids.tolist(), truth.tolist(), ticks, pose)
        assert set(ind) == set(first) == set(s.MODES)
        for key, call in ind.items():
            assert first[key] == call.tolist()
        return first

    base = run(y)
    for j in (36, 37, 45, 46, 99, 100, 101, 140, 155):
        bad = y.copy()
        bad[j:] ^= 1
        trial = run(bad)
        for k in s.MODES:
            assert base[k][: j - 35] == trial[k][: j - 35]


@pytest.mark.parametrize("age", [63, 64, 65, 66])
def test_absent_person_returns(age):
    n = 132
    x = [0] * n
    people = [1] * n
    truth = [0] * n
    for j in (n - 1 - age, n - 2, n - 1):
        people[j] = 3
    truth[n - 1 - age] = truth[n - 2] = 1
    result = s.propose(x, x, people, truth, [], [0] * (n - 36))
    assert result["cut"][-1] == int(age <= 64)
    assert result["clock"][-1] == 0


def test_alarm_and_periodic_cut_clear_different_rows():
    n = 156
    a = [0] * n
    h = [0] * n
    y = [0] * n
    ids = [1] * n
    for j in (90, 91, 96, 100):
        ids[j] = 2
    for j in (90, 91):
        y[j] = 1
    out = s.propose(a, h, ids, y, [120], [0] * 60 + [1] * 60)
    assert out["cut"][60] == 0 and out["clock"][60] == 1
    assert out["clock"][64] == 0 and out["window"][64] == 0
    y[96] = 1
    repeated = s.propose(a, h, ids, y, [120], [0] * 60 + [1] * 60)
    assert repeated["clock"][64] == 0 and repeated["window"][64] == 1
    assert repeated["cut"][64] == 0


def test_debits_are_independent_of_cuts():
    a = [1] * 9
    y = [0] + [1] * 8
    ids = [1, 1, 1, 1, 1, 2, 2, 2, 1]
    assert s.evaluate(a, [0] * 9, y, ids, True) == [
        True,
        False,
        False,
        False,
        False,
        True,
        True,
        True,
        False,
    ]
    assert not any(s.evaluate(a, [0] * 9, y, ids, False))
