"""Causal timing, complementary actions, and exhaustive tiny-history oracles."""

import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import after_action_scores as main
import check_after_action as other


@pytest.mark.parametrize("name", main.METHODS)
@pytest.mark.parametrize("n", range(1, 7))
def test_all_histories_all_single_faults(name, n):
    for word in product((False, True), repeat=n):
        trace = tuple((3 if j % 2 == 0 else 10, v) for j, v in enumerate(word))
        cost, _ = main.decisions(trace, name)
        options = []
        for err in range(cost + 1):
            paid, route = main.decisions(trace, name, err)
            assert paid == sum(fee for _, fee in route)
            options.append(tuple(route))
            balance = 0
            for bit, (taken, _) in zip(word, route, strict=True):
                balance += taken * (2 * bit - 1)
                if name.startswith("safe"):
                    assert balance >= -int(name[-1])
                if name in ("zero", "before"):
                    assert balance >= 0
        assert sorted(options) == sorted(other.worlds(name, trace))


@pytest.mark.parametrize("name", sorted(set(main.METHODS) - {"before"}))
def test_current_or_future_truth_cannot_change_current_action(name):
    for word in product((False, True), repeat=6):
        values = tuple((9, b) for b in word)
        _, path = main.decisions(values, name)
        for j in range(6):
            altered = tuple((9, q if t < j else not q) for t, q in enumerate(word))
            _, fresh = main.decisions(altered, name)
            assert path[:j] == fresh[:j] and path[j][0] == fresh[j][0]


@pytest.mark.parametrize("approved", [0, 1])
@pytest.mark.parametrize("right", [False, True])
def test_payoff_must_follow_actual_action(approved, right):
    observed = approved == right
    assert other.recover(approved, observed) == right
    assert other.recover(1 - approved, observed) != right


def test_false_success_breaks_unprotected_credit():
    sequence = [(3, False)] * 4
    assert main.decisions(sequence, "naive1", 1)[1] == [(1, 1), (1, 1), (1, 1), (0, 0)]
    assert main.decisions(sequence, "safe1", 1)[1] == [(1, 2), (0, 0), (0, 0), (0, 0)]
    with pytest.raises((ValueError, RuntimeError)):
        main.decisions(sequence, "safe1", 2)


def brute(paths, b):
    # All policies on all observable prefixes, with branches for either next payoff.
    states = {}
    for path in paths:
        prefix = ()
        for key, value in path:
            states.setdefault((*prefix, key), len(states))
            prefix = (*prefix, key, value)
    best = 0
    for actions in product((0, 1), repeat=len(states)):
        gain = 0
        feasible = True
        for path in paths:
            prefix = ()
            room = b
            for key, value in path:
                used = actions[states[(*prefix, key)]]
                if used and not room:
                    feasible = False
                gain += value * used
                room += value * used
                prefix = (*prefix, key, value)
        if feasible:
            best = max(best, gain)
    return best


@pytest.mark.parametrize("n", range(1, 5))
def test_optimal_recursion_matches_policy_enumeration(n):
    paths = [
        [(3, 1), (9, -1), (11, 1), (3, 1)],
        [(3, 1), (9, 1), (11, -1), (3, -1)],
        [(3, -1), (9, 1), (10, 1), (3, 1)],
    ]
    paths = [p[:n] for p in paths]
    result = main.upper(paths)
    assert result == other.bound(paths)
    assert result["history"] == [brute(paths, b) for b in (0, 1, 2, n)]


def test_ex_post_choices_must_agree_on_identical_pasts():
    paths = [[(11, 1)], [(11, -1)]]
    assert main.upper(paths)["history"] == [0, 0, 0, 0]
    paths.append([(10, 1)])
    assert main.upper(paths)["history"] == [0, 1, 1, 1]
