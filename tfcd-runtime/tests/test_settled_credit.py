"""Exhaust the conditional voting tree before trusting checks on full streams."""

import itertools
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_settled_credit as other
import settled_credit_scores as model


@pytest.mark.parametrize("style", model.METHODS)
@pytest.mark.parametrize("length", range(8))
def test_siblings(style, length):
    for y in itertools.product((0, 1), repeat=length):
        cost, chosen = model.schedule(y, style)
        alternatives = other.expand(style, tuple(bool(w) for w in y))
        assert tuple(chosen) == alternatives[0]
        seen = []
        for error in range(cost + 1):
            fee, actions = model.schedule(y, style, error)
            assert fee == sum(v for _, v in actions)
            seen.append(tuple(actions))
            if style in ("first", "two", "withdraw", "pair", "confirm"):
                net = 0
                for bit, (kept, _) in zip(y, actions, strict=True):
                    net += kept * (1 if bit else -1)
                    assert net >= 0
        assert Counter(seen) == Counter(alternatives)
        with pytest.raises(RuntimeError, match="unreachable"):
            model.schedule(y, style, cost + 1)


def test_spend_both_points():
    # The two successful changes pay for one unsupported adoption and one wrong reply.
    truth = [1, 1, 0, 0]
    amount, ledger = model.schedule(truth, "two", 5)
    assert amount == 5 and ledger == [(1, 2), (1, 2), (1, 0), (1, 1)]
    assert sum((1 if y else -1) * x for y, (x, _) in zip(truth, ledger, strict=True)) == 0
    assert model.schedule(truth, "withdraw", 5)[1] == [(1, 2), (1, 2), (0, 0), (1, 1)]


def test_after_early_error_must_recount():
    truth = [1, 1, 1, 0]
    assert model.schedule(truth, "two") == (5, [(1, 2), (1, 2), (1, 0), (0, 1)])
    assert model.schedule(truth, "two", 2) == (6, [(0, 2), (1, 2), (1, 2), (1, 0)])
    # A false first reply causes a second check even if the clean case has one reply.
    assert model.schedule([0], "two", 1) == (2, [(0, 2)])


def test_blind_prefix_and_visibility():
    for t in range(6):
        outcomes = [1, 0, 1, 1, 0, 1]
        changed = outcomes.copy()
        changed[t] = 1 - outcomes[t]
        for mode in model.METHODS:
            _, left = model.schedule(outcomes, mode)
            _, right = model.schedule(changed, mode)
            assert left[:t] == right[:t]
            # Deciding whether to ask precedes the reply. A second question may depend on it.
            assert bool(left[t][1]) == bool(right[t][1])
            if not left[t][1]:
                assert left[t] == right[t]
    assert tuple(j for j in range(16) if other.include(j)) == model.IDENTIFIERS


def test_lower_bound_can_fail_for_unverified_first_use():
    assert model.schedule([0], "single", 1) == (1, [(1, 1)])
    assert model.schedule([0], "direct") == (0, [(1, 0)])
    assert model.schedule([0], "two", 1) == (2, [(0, 2)])


def test_restore_path_context():
    assert model.schedule([1, 1], "two")[1] == [(1, 2), (1, 2)]
    assert model.schedule([0], "two")[1] == [(0, 1)]
    assert model.schedule([1, 1, 0], "two")[1][-1] == (1, 0)


def test_unsupported_mode():
    with pytest.raises(RuntimeError, match="mode"):
        model.schedule([0], "missing")
