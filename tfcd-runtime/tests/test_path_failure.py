"""A batch can protect each path while leaving a particular recipient worse off."""

import sys
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_path_failure as check
import path_failure_scores as study


@pytest.mark.parametrize("slack", range(13))
def test_ascending_and_descending_losses_against_all_subsets(slack):
    base = slack + 20
    for losses in ((), (0, 0, 0), (3, 2, 1, 5, 0), (1, 1, 3, 1), (12, 3, 3, 2, 5, 0, 1)):
        answers = [min(base - sum(t) for t in combinations(losses, k)) for k in range(len(losses) + 1)]
        k = next((k for k, v in enumerate(answers) if v < 20), None)
        expected = None if k is None else [k, str(answers[k - 1]), str(answers[k])]
        assert study.threshold(base, losses, 20) == expected
        assert study.threshold(base, tuple(reversed(losses)), 20) == expected
        assert check.failure(base, Counter(x for x in losses if x), 20) == expected


def test_strict_comparison_requires_exact_rational_positivity():
    unit = 10**22
    losses = (unit - 1, 1, 1)
    assert study.threshold(unit, losses, 1, unit) == [2, str(Fraction(1, unit)), "0"]
    assert study.threshold(unit, losses, 0, unit) == [3, "0", str(Fraction(-1, unit))]


def test_person_and_path_can_disagree():
    events = [(True, [(160, 1)]), (False, [(161, -1)])]
    score = study.trial(events, [3, 3], 0)
    assert score[160] + score[161] == 0
    assert score[161] == -1 and score[192] == -2


@pytest.mark.parametrize("length", range(1, 9))
def test_depth_first_branches_recover_raw_billed_ordinals(length):
    for bits in product((True, False), repeat=length):
        events = [(3, 0, 3, 1, 0, 1 if b else -1, Fraction()) for b in bits]
        original = [(b, [(190, 1 if b else -1)]) for b in bits]
        lines = check.replies(events)
        bill = -study.trial(original, [3] * length, 0)[192]
        assert len(lines) == bill + 1
        for j, scored in enumerate(lines):
            sampled = study.trial(original, [3] * length, j)
            assert (sampled[190], sampled[192]) == (scored[190], scored[192])


def test_first_ineligible_opportunity_cannot_authorize_itself():
    start = (10, 0, 3, 1, 0, 1, Fraction())
    core = (9, 0, 3, 1, 0, 1, Fraction())
    assert check.replies([start]) == []
    assert check.replies([start, core]) == check.replies([core])
    assert check.replies([core, start]) != check.replies([core])


def test_loss_bound_not_the_sum_of_losses_for_different_recipients():
    clean = (6, 7)
    scores = [(3, 7), (6, 2), (5, 4)]
    # The two worst individual scores cannot occur under the same single fault.
    for i, target in enumerate((4, 3)):
        loss = clean[i] - min(s[i] for s in scores)
        assert study.threshold(clean[i], [loss], target) == [1, str(clean[i]), str(target - 1)]
    joint = sum(clean) - min(map(sum, scores))
    assert study.threshold(sum(clean), [joint], 8) is None
    assert study.threshold(sum(clean), [joint], 9) == [1, "13", "8"]


def test_clean_failure_cannot_be_interpreted_as_one_fault():
    with pytest.raises((ValueError, RuntimeError)):
        study.threshold(1, [1, 2], 2)
    with pytest.raises((RuntimeError, ValueError)):
        study.threshold(10, [1, -1], 1)
