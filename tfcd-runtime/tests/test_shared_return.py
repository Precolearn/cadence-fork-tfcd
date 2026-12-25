"""Order of prior support, loss, recovery, and a counterexample for first-hit metrics."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_shared_return as check
import shared_return_scores as run


@pytest.mark.parametrize("n", [17, 18, 24])
@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("now", [5, 6])
@pytest.mark.parametrize("good", [4, 5])
def test_qualification_boundaries(n, count, now, good):
    # Warm-up errors at the start, followed by exactly one worst 8-step block.
    receipts = np.zeros(120, "u1")
    h = np.ones_like(receipts)
    long = h.copy()
    c = receipts.copy()
    c[: 24 - n] = 1
    c[24 + count : 32] = 1
    c[40 : 48 - now] = 1
    long[40 : 40 + good] = 0
    votes, flags = run.decide(h, c, long, h, h, receipts)
    ok = n >= 18 and count <= 2 and now >= 6 and good <= 4
    assert flags[-1, 48] == ok and votes[-1, 48] == (not ok)
    assert flags[1, 32] == (count <= 2 and n >= 18)
    assert not flags[2, 32]
    assert not flags[:, :24].any()


def test_dip_expires_on_the_exact_tick():
    z = np.zeros(120, "u1")
    c = z.copy()
    c[24:30] = 1
    h = 1 - z
    _, flags = run.decide(h, c, h, h, h, z)
    assert np.flatnonzero(flags[1]).tolist() == [30, 31, 32]
    assert flags[-1, 56] and not flags[-1, 57]
    assert run.first_alarm(flags, 30) == 2
    assert run.first_alarm(flags, 29) == 3
    assert run.first_alarm(flags, 21) == 4


@pytest.mark.parametrize("k", [40, 47, 60])
def test_branches_do_not_separate_before_receipt(k):
    base = np.arange(120) % 2
    y, r = run.branches(base, k)
    assert np.array_equal(y[0], y[6]) and np.array_equal(r[3], r[6])
    assert np.array_equal(y[2], y[7]) and np.array_equal(r[0], r[7])
    actions = np.zeros((8, 1, 120), "u1")
    actions[:, 0, 1:] = r[:, :-1]
    run.require_twins(actions, actions, k)
    for branch, step in [(0, 119), (1, k + 1), (3, k + 8), (4, k + 20), (5, k + 36), (6, 119)]:
        copy = actions.copy()
        copy[branch, 0, step] ^= 1
        with pytest.raises((ValueError, RuntimeError)):
            run.require_twins(actions, copy, k)


@pytest.mark.parametrize("seed", [14, 83, 95, 117, 203])
def test_past_only_and_scalar_replay(seed):
    z = np.random.default_rng(seed).integers(2, size=(6, 120), dtype="u1")
    expected = run.decide(*z)
    other = check.scalar(*z.tolist())
    for a, b in zip(expected, other, strict=True):
        assert np.array_equal(a, b)
    for t in [0, 7, 8, 23, 24, 31, 32, 47, 48, 59, 80, 119]:
        new = z.copy()
        new[-1, t:] ^= 1
        new[:-1, t + 1 :] ^= 1
        for a, b in zip(run.decide(*new), expected, strict=True):
            assert np.array_equal(a[:, : t + 1], b[:, : t + 1])


def test_both_worlds_can_pass_once():
    y, _ = run.branches(np.zeros(120, "u1"), 40)
    choices = np.zeros((8, 1, 120), "u1")
    choices[:, :, 59:] = 1
    assert run.recovery_pair(choices, y, 40) == [[19, 23, 0, 20, 1, 1, 1]]
    assert check.twins(choices, y, 40).tolist() == [[19, 23, 0, 20, 1, 1, 1]]
    choices[7, 0, 40] ^= 1
    with pytest.raises((ValueError, RuntimeError)):
        run.recovery_pair(choices, y, 40)


def test_concentrated_losses_are_counted_even_when_total_positive():
    x = np.zeros((11, 4), "u1")
    x[-1, :3] = 1
    owner = np.array([0, 1, 1, 0])
    y = np.array([0, 1, 1, 0])
    flags = np.ones((5, 4), "u1")
    part = run.summarize([run.measure(x, flags, y, owner, slice(None), 2)])
    assert part["gain"] == 1 and part["people"] == [-1, 2]
    assert part["prefix_harm"] == part["used"] == 1 and part["min_prefix"] == -1
    assert part["ready"] == 4 and part["wins"] == 2 and part["losses"] == 1
