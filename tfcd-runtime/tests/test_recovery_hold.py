"""Earliest recovery, endpoint quality and continuous recovery are distinct events."""

import io
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_recovery_hold as independent
import check_recovery_hold_bound as proof
import recovery_hold_scores as score


@pytest.mark.parametrize("shift", range(24))
def test_last_of_23_windows(shift):
    x = np.zeros((1, 82), bool)
    x[0, :20] = True
    x[0, 20 + shift :] = True
    first, fails = score.windows(x)
    assert first[0] == 20 + max(0, shift - 1)
    assert fails[0].tolist() == [False] * 6


@pytest.mark.parametrize("at", [0, 1, 2, 18, 19, 20, 21, 22, 23, 24, 38, 39, 40, 41, 42, 43, 60])
def test_two_adjacent_mistakes(at):
    x = np.ones((1, 82), bool)
    x[0, 20 + at : 22 + at] = False
    hit, fail = score.windows(x)
    assert hit[0] == (20 if at >= 19 else 21 + at)
    assert fail[0].tolist() == [
        False,
        False,
        22 <= at <= 40,
        42 <= at <= 60,
        19 <= at <= 40,
        19 <= at <= 60,
    ]


def test_endpoints_miss_a_temporary_dip_and_a_permanent_failure():
    x = np.ones((4, 82), bool)
    x[0, 61:63] = False
    x[1, 20:] = False
    x[2, :20] = False
    x[3, 20:44] = False
    first, errors = score.windows(x)
    assert first.tolist() == [20, 0, 20, 0]
    assert errors.tolist() == [
        [False, False, False, False, False, True],
        [False, True, True, True, False, False],
        [True, False, False, False, False, False],
        [False, True, True, False, False, False],
    ]
    with pytest.raises((ValueError, RuntimeError)):
        score.windows(x[:, :81])


@pytest.mark.parametrize("seed", range(6))
def test_independent_rolling_scores_against_literal_windows(seed):
    rng = np.random.default_rng(580 + seed)
    rows = rng.random((150, 82)) < rng.uniform(0.72, 1, (150, 1))
    hits, bad = score.windows(rows)
    for row, hit, errors in zip(rows, hits, bad, strict=True):
        reached = [row[n : n + 20].sum() >= 19 for n in range(20, 63)]
        time = 20 + reached.index(True) if any(reached[:23]) else 0
        flags = [
            row[:20].sum() < 19,
            not time,
            not reached[22],
            not reached[42],
            bool(time and not all(reached[time - 20 : 23])),
            bool(time and not all(reached[time - 20 :])),
        ]
        assert hit == time and flags == errors.tolist()
        wrong = sum(1 << j for j, b in enumerate(row) if not b)
        assert independent.status(wrong) == (time, tuple(flags))


def test_fourth_subsequent_check_can_be_exposed():
    sites = [5 * j for j in range(85)]
    asked = sum(1 << j for j in sites)
    wrong = sum(1 << k for k in [0, 5, 13, 20, 40, 60, 65, 70, 90])
    assert independent.leaks(asked, wrong) == [0, 40, 60, 90]
    with pytest.raises((ValueError, RuntimeError)):
        independent.leaks(0, 0)
    with pytest.raises((ValueError, RuntimeError)):
        independent.take(io.BytesIO(bytes(254)), sha256())


@pytest.mark.parametrize("n", range(38, 43))
def test_independent_twin_counts(n):
    words = proof.hit_words(n)
    assert len(words) == proof.split_count(n)
    assert {word ^ ((1 << n) - 1) for word in words} == words
    assert all(proof.qualify([(w >> j) & 1 for j in range(n)]) for w in words)


def test_witness_limits():
    assert not proof.qualify([1] * 19 + [0] * 18)
    assert proof.qualify([1] * 19 + [0] * 19)
    assert len(proof.hit_words(38)) == 4
    x = [1] * 23 + [0] * 26
    assert [i for i in range(8) if proof.qualify(x[i : i + 42])] == list(range(5))
