"""Check costs, decision-time visibility and calibration class coverage on small exact cases."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_second_vote import compare, majority_check
from second_vote_eval import FIXED, cost, fit, keys, resolve, votes


def test_wrong_first_vote_uses_its_displayed_class():
    hist = np.zeros((4, 32), int)
    hist[0, :4] = [60, 2, 3, 4]
    hist[3, 1] = 1
    assert fit(hist, 32) == {1}
    assert fit(hist, 2) == set(range(1, 32, 2))
    assert cost(fit(hist, 2), hist)["extra"] == 6
    assert cost(fit(hist, 32), hist)["extra"] == 2
    assert cost(FIXED["failure"], hist)["either"] == 1


def test_minimum_cost_includes_even_zero_frequency_harmful_keys():
    h = np.zeros((4, 32), int)
    h[0, :4] = [110, 0, 6, 1]
    h[3, [1, 3]] = 1
    table = fit(h, 32)
    assert table == {1, 3}
    protected = []
    for bits in product((True, False), repeat=4):
        rec = cost({i for i, b in enumerate(bits) if b}, h)
        if not rec["either"]:
            protected.append(rec["extra"])
    assert min(protected) == 1 == cost(table, h)["extra"]


def test_split_cells_can_lose_coverage_on_another_group():
    donor = np.zeros((4, 32), int)
    donor[3, 29] = 1
    recipient = np.zeros_like(donor)
    recipient[3, 13] = 1
    assert cost(fit(donor, 16), recipient)["either"] == 0
    assert cost(fit(donor, 32), recipient)["either"] == 1


@pytest.mark.parametrize("lag", [0, 4])
def test_local_reference_strictly_precedes_decision(lag):
    x = np.zeros((680, 4))
    y = np.ones(680, bool)
    a = np.zeros(680, bool)
    q = np.zeros(680, bool)
    q[:8] = True
    ids = keys(x, y, a, q, lag)
    assert ids[lag] < 16 <= ids[lag + 1]
    assert not ids[1] & 2
    assert np.array_equal(ids, compare(x, y, a, q, lag))


def test_unpaid_or_pending_does_not_enter_keys():
    x = np.zeros((680, 4))
    y = np.zeros(680, bool)
    a = np.ones(680, bool)
    q = np.zeros(680, bool)
    q[[2, 675, 676, 679]] = True
    assert len(keys(x, y, a, q, 4)) == 2
    assert len(keys(x, y, a, q, 0)) == 4


def test_cost_bound_needs_whole_vote_assumption():
    assert votes() == majority_check() == 16
    assert resolve(1, (0, 1, 0), True) == (1, 3)
    assert resolve(1, (1, 0, 0), False) == (0, 1)
    assert resolve(1, (1, 1, 0), True) == (0, 2)


def test_local_disagreement_uses_inferred_target():
    for a, local, ok in product((0, 1), repeat=3):
        code = (16 if a != local else 0) + ok
        inferred = a if ok else 1 - a
        assert (code in FIXED["conflict"]) == (inferred != local)
