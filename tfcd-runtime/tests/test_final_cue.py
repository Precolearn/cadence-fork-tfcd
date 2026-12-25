"""A frozen cue is a way to query a fixed state, not evidence for the current rule."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from final_cue_eval import adopted, terminal


def test_instant_eligibility_requires_last_check():
    m = np.zeros((3, 3, 680), dtype="u1")
    m[:, 1, [5, 678]] = 1
    assert terminal(m, 0) is None
    m[:, 1, 678] = 0
    m[:, 1, 679] = 1
    j, row = terminal(m, 0)
    assert j == 679 and np.shares_memory(row, m[2])


def test_outstanding_requests_cannot_become_final_evidence():
    m = np.zeros((6, 3, 680), dtype="u1")
    m[:, 1, [0, 1, 672, 676, 679]] = 1
    m[3, 1, 677] = 1
    m[3, 0, 677] = 1
    j, row = terminal(m, 4)
    assert j == 672 and np.shares_memory(row, m[3])
    m[3, 0, 676] = 1
    with pytest.raises(RuntimeError, match="prefix mismatch"):
        terminal(m, 4)


def test_extra_settled_query_rejects_wrong_pair():
    m = np.zeros((3, 3, 680), dtype="u1")
    m[:, 1, [0, 674]] = 1
    m[2, 1, 675] = 1
    with pytest.raises(RuntimeError, match="changed settled"):
        terminal(m, 4)


@pytest.mark.parametrize("lag,j", [(0, 679), (4, 672), (4, 673), (4, 674), (4, 675)])
def test_false_alarm_and_true_reversal_supply_same_target(lag, j):
    actual = np.arange(680) % 2
    issued = (np.arange(680) % 5 == 0).astype(int)
    query = np.arange(680) % 4 == j % 4
    changed = actual.copy()
    changed[j:] ^= 1
    wrong = adopted(issued, query, actual, j, lag, True)
    current = adopted(issued, query, changed, j, lag, False)
    clean = adopted(issued, query, actual, j, lag, False)
    assert wrong == current and wrong[-1] != (j, actual[j])
    assert clean[:-1] == wrong[:-1] and clean[-1] == (j, actual[j])


def test_another_visible_answer_can_break_equivalence():
    x = np.zeros(680, int)
    q = np.ones(680, bool)
    y = x.copy()
    y[674:] = 1
    assert adopted(x, q, x, 674, 4, True) != adopted(x, q, y, 674, 4, False)
