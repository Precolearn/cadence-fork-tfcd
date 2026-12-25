"""Agreement does not imply independent observations or personal protection."""

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_local_witness as second
import local_witness_scores as first


@pytest.mark.parametrize("good_long", range(9))
@pytest.mark.parametrize("good_shared", [3, 4, 8])
def test_every_qualification_edge(good_long, good_shared):
    zero = np.zeros(26, dtype="u1")
    c = zero.copy()
    old = zero.copy()
    old[16 + good_long : 24] = 1
    c[16 + good_shared : 24] = 1
    c[24] = old[24] = 1
    action, flags = first.choices(zero, c, old, zero, zero, zero)
    assert (action[-1, :24] == 0).all()
    assert action[-1, 24] == int(good_long >= 7 and good_shared >= 4)
    assert flags[2, 24] == action[-1, 24]
    assert action[-1, 25] == 0
    old[24] = 0
    assert first.choices(zero, c, old, zero, zero, zero)[0][-1, 24] == 0


@pytest.mark.parametrize("k", [40, 59, 77])
def test_observational_twins_and_branch_timing(k):
    rng = np.random.default_rng([k, 41])
    a = rng.integers(2, size=120, dtype=np.uint8)
    truth, shown = first.forces(a, k)
    assert np.array_equal(truth[0], truth[1])
    assert np.array_equal(shown[0, :k], shown[1, :k])
    assert np.array_equal(shown[1, : k + 1], shown[2, : k + 1])
    assert np.array_equal(shown[2, : k + 20], shown[3, : k + 20])
    assert np.array_equal(truth[3, k + 20 :], a[k + 20 :])
    p = np.zeros((4, 12, 120), dtype="u1")
    p[1, :, k + 1 :] = 1
    p[2:, :, k + 1 :] = 1
    p[3, :, k + 21 :] = 0
    first.require_prefixes(p, k)
    for row, j in [(0, k), (1, k + 1), (3, k + 20)]:
        b = p.copy()
        b[row, 0, j] ^= 1
        with pytest.raises((ValueError, RuntimeError)):
            first.require_prefixes(b, k)


@pytest.mark.parametrize("trial", [6, 10, 17, 52])
def test_full_decisions_and_future_corruptions(trial):
    z = np.random.default_rng(trial).integers(2, size=(6, 120), dtype="u1")
    decisions, flags = first.choices(*z)
    assert (decisions[-1][z[0] == z[1]] == z[0][z[0] == z[1]]).all()
    other, hints = second.control(*z.tolist())
    assert np.array_equal(other, decisions) and np.array_equal(flags, hints)
    for t in [0, 8, 23, 24, 60, 110]:
        changed = z.copy()
        changed[-1, t:] ^= 1
        changed[:-1, t + 1 :] ^= 1
        routes, indicators = first.choices(*changed)
        assert np.array_equal(decisions[:, : t + 1], routes[:, : t + 1])
        assert np.array_equal(flags[:, : t + 1], indicators[:, : t + 1])


def test_random_expectation_holds_the_dispute_count_per_history_constant():
    x = np.zeros((12, 3), dtype="u1")
    x[1] = 1
    x[11, 0:2] = 1
    flags = np.zeros((3, 3), int)
    owners = np.array([0, 1, 0])
    truth = np.array([1, 0, 1])
    row = first.grade(x, flags, owners, truth, slice(None), 2)
    assert row[-1] == Fraction(2, 3)
    profile = first.pack([row])
    assert profile["gain"] == 0 and not profile["safe"] and profile["all_paths"]
    assert profile["people"] == [1, -1]
    assert profile["counts"][:6] == [3, 2, 1, 1, 1, 0]
    hypothetical = x.copy()
    hypothetical[1] = 0
    with pytest.raises((RuntimeError, ValueError)):
        first.grade(hypothetical, flags, owners, truth, slice(None), 2)


def test_when_both_models_are_wrong_there_is_no_choice():
    z = np.zeros((12, 3), dtype="u1")
    y = np.ones(3, dtype="u1")
    row = first.grade(z, z[:3], np.zeros(3, int), y, slice(None), 1)
    result = first.pack([row])
    assert result["scores"]["oracle"] == result["gain"] == 0
    assert result["counts"][:6] == [0, 0, 0, 0, 0, 3]
    assert result["random"] == "0" and not result["beats"]


def test_no_credit_for_nonbinary_proposals():
    x = np.zeros((6, 42), dtype=int)
    x[1, -1] = 2
    with pytest.raises((RuntimeError, ValueError)):
        first.choices(*x)
