"""Counterexamples for reuse, missing votes and source substitution without HAR data."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_substitution import audit, retrieve, route
from substitution_eval import CASES, choose, responses, simulate


@pytest.mark.parametrize("case", CASES)
def test_reconstructed_votes_and_causality(case):
    seed = (1, 0, 15)
    rng = np.random.default_rng(17)
    x = rng.integers(0, 3, (680, 4)).astype(float)
    y = rng.integers(0, 2, 680)
    shifted = y.copy()
    shifted[140:] ^= 1
    lag = 8 if case == "late" else 4
    sources = {k: rng.integers(0, 2, 680) for k in ("dual", "matched", "own", "native")}
    mask, labels, votes, wrong = responses(seed, case, y, shifted)
    schedule, truth, cost, bad = audit(case, seed, y, shifted)
    assert np.array_equal(mask, schedule) and np.array_equal(labels, truth)
    assert votes == cost and wrong == bad
    assert len(np.flatnonzero(mask)) == 340
    assert np.all(mask[:64])
    if case == "stale":
        assert bad > 220
        for first, second in zip(responses(seed, case, y, y), responses(seed, "even", y, y), strict=True):
            assert np.array_equal(first, second)
    paths = simulate(x, sources, mask, labels, lag)
    assert len(paths) == 15
    for name, k, lock in (("local", 64, False), ("early", 64, True), ("short", 16, False)):
        assert np.array_equal(paths[name], retrieve(x, mask, labels, lag, k, lock))
    assert np.array_equal(paths["local"][:69], paths["early"][:69])
    assert not np.array_equal(paths["local"], paths["early"])
    for name in [*sources, "early", "short", "opposite"]:
        expected = route(paths[name], paths["local"], mask, labels, lag)
        assert np.array_equal(paths["use_" + name], expected)
    alt = simulate(x, sources, mask, labels ^ (np.arange(680) >= 140), lag)
    for name, a in paths.items():
        end = 140 + lag + 1
        assert np.array_equal(a[:end], alt[name][:end])


def test_blind_alignment_cannot_expose_a_hidden_reversal():
    c, h = np.ones(100, dtype=int), np.zeros(100, dtype=int)
    mask = np.ones(100, dtype=int)
    feedback = h.copy()
    visible = feedback.copy()
    visible[49:] ^= 1
    assert not any(choose(c, h, mask, feedback, 4))
    assert np.flatnonzero(choose(c, h, mask, visible, 4))[0] == 55


def test_only_the_first_64_confirmed_observations_enter_the_snapshot():
    x = np.zeros((100, 4))
    all_steps = np.ones(100, dtype=bool)
    answers = np.ones(100, dtype=int)
    answers[:64] = 0
    shared = {k: answers for k in ("dual", "matched", "own", "native")}
    paths = simulate(x, shared, all_steps, answers, 4)
    assert not any(paths["early"])
    assert np.flatnonzero(paths["local"])[0] == 71
    assert np.flatnonzero(paths["short"])[0] == 71
