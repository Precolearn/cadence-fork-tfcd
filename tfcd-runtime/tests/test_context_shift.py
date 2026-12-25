"""Certify the distinction between an observed sign change and an actionable difference."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_context_shift as check
import context_shift_scores as study


@pytest.mark.parametrize("width,n", [(2, 0), (2, 4), (3, 3), (4, 2)])
@pytest.mark.parametrize("robust", [True, False])
def test_exact_possible_best(width, n, robust):
    for entries in product((0, 1), repeat=width * n):
        errors = np.array(entries, int).reshape(n, width)
        valid = set()
        for flip in range(-1, n if robust else 0):
            loss = errors.copy()
            if flip >= 0:
                loss[flip] = 1 - loss[flip]
            scores = loss.sum(axis=0).tolist()
            valid.update(i for i, x in enumerate(scores) if x == min(scores))
        assert set(np.flatnonzero(study.leaders(errors, robust))) == valid
        assert check.winners(errors == 0, robust) == valid


@pytest.mark.parametrize("cut", [40, 52, 77])
def test_same_first_bad_observation(cut):
    bank = np.array([[0, 1]] * 120)
    stable = np.zeros(120, int)
    once = stable.copy()
    once[cut] = 1
    changed = stable.copy()
    changed[cut:] = 1
    for sequence in (stable, once, changed):
        alarms = check.signals(bank, sequence)
        for method in study.ALERTS:
            assert study.alarm(bank != sequence[:, None], method) == alarms[method]
        if sequence is changed:
            assert alarms["sign"] == cut + 12
        else:
            assert alarms["sign"] == 0


def test_refuse_uninformative_first_window():
    loss = np.tile(np.array([[0, 1], [1, 0]]), (60, 1))
    assert study.alarm(loss, "sign") == -1
    assert study.alarm(loss, "raw") == -1
    assert study.alarm(loss, "rank") == 0


def test_equal_best_defers_to_current_local():
    observed = np.array([0, 1, 0, 1])
    proposed = np.array([[1, 0], [1, 0], [1, 0], [1, 0]])
    assert study.choose(proposed, observed, "recent").tolist() == [0, 0, 0, 0]


@pytest.mark.parametrize("method", study.CHOICES)
def test_no_later_report_changes_previous_action(method):
    rng = np.random.default_rng(29140)
    bank = rng.integers(0, 2, size=(44, 6))
    history = rng.integers(0, 2, size=44)
    reference = study.choose(bank, history, method)
    for i in range(len(history)):
        other = history.copy()
        other[i:] ^= 1
        assert np.array_equal(study.choose(bank, other, method)[: i + 1], reference[: i + 1])


def test_changing_readouts_but_no_sign_reversal():
    loss = np.zeros((120, 2), int)
    loss[:20, 1] = 1
    loss[20:40, 0] = 1
    assert study.alarm(loss, "sign") == 40
    loss[20:31, 0] = 0
    assert study.alarm(loss, "sign") == 0
    assert study.alarm(loss, "rank") == 40
