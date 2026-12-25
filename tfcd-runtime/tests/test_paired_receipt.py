"""A positive past outcome is only one claim, never a duplicate guarantee of the current outcome."""

import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_paired_receipt as checker
import check_paired_replay as rebuild
import paired_receipt_scores as scores
import paired_replay_scores as replay


@pytest.mark.parametrize("mode", scores.RULES)
@pytest.mark.parametrize("gap", [1, 4, 8, 32])
def test_enumerated_delays_all_single_errors(mode, gap):
    ticks = [60, 61, 61 + gap, 63 + gap, 68 + gap, 99 + gap]
    for seq in product((False, True), repeat=len(ticks)):
        n, clean = scores.simulate(ticks, seq, mode)
        reference = scores.simulate(ticks, seq, "original")[1]
        if not mode.startswith("skip"):
            assert [a[0] for a in reference] == [a[0] for a in clean]
        actual = []
        for index in range(n + 1):
            price, steps = scores.simulate(ticks, seq, mode, index)
            actual.append(tuple(steps))
            assert price == sum(p + q for _, p, q in steps)
            net = 0
            for good, (taken, cost, old) in zip(seq, steps, strict=True):
                assert cost <= 2 and old <= 1
                net += taken * (2 * good - 1)
                assert net >= 0
        result = checker.branches(mode, list(zip(ticks, seq, strict=True)))
        assert sorted(actual) == sorted(tuple(s[:3] for s in path) for path in result)


@pytest.mark.parametrize("lag", (1, 4, 8, 32))
def test_pay_once_for_earlier_loan_never_before_due(lag):
    asked = []

    def yes(i):
        asked.append(i)
        return True

    times = [60, 61, 61 + lag, 62 + lag, 65 + lag, 99 + lag, 175 + lag]
    path = scores.choose(times, "replace-" + str(lag), yes)
    assert asked == [0, 0, 2, 1, 4, 6]
    assert path[2] == (1, 1, 1) and path[4] == (1, 1, 0)
    if lag > 1:
        assert scores.simulate([60, 61, 60 + lag], [True] * 3, "replace-" + str(lag))[1][-1] == (1, 2, 0)


def test_current_loss_can_still_be_safe_when_paid_from_earlier_true_win():
    # At time 62 the only bad report is the first vote on the current action.
    word = (True, True, False, False)
    fee, path = scores.simulate([60, 61, 62, 63], word, "replace-1", 3)
    assert fee == 4 and path == [(1, 2, 0), (1, 0, 0), (1, 1, 1), (1, 0, 0)]
    assert sum(a * (2 * b - 1) for (a, _, _), b in zip(path, word, strict=True)) == 0


def test_wrong_old_vote_must_not_grant_two_extra_loans():
    bits = [True, False, True, False, False]
    cost, path = scores.simulate(range(60, 65), bits, "replace-1", 4)
    assert cost == 5 and path == [(1, 2, 0), (1, 0, 0), (1, 1, 1), (1, 0, 0), (0, 1, 0)]
    assert sum(2 * b - 1 for b in bits) == -1
    assert sum(a * (2 * b - 1) for (a, _, _), b in zip(path, bits, strict=True)) == 0


def test_different_answers_to_distinct_questions_do_not_exhaust_the_error():
    ticks = range(60, 65)
    word = [True, False, True, True, True]
    assert scores.simulate(ticks, word, "replace-1")[1][2] == (1, 2, 1)
    assert scores.simulate(ticks, word, "skip-1")[1][2] == (0, 1, 1)
    assert scores.simulate(ticks, word, "replace-1", 5)[1][2] == (0, 2, 1)
    assert scores.simulate(ticks, word, "early-1")[1][2] == (1, 2, 1)


@pytest.mark.parametrize("mode", ["replace-1", "skip-1", "early-1"])
def test_negative_early_reply_and_uncharged_events_do_not_peek(mode):
    ticks = range(60, 66)
    for bits in product((False, True), repeat=6):
        steps = scores.simulate(ticks, bits, mode)[1]
        for i, (_, due, _) in enumerate(steps):
            alt = [b if j < i else not b for j, b in enumerate(bits)]
            after = scores.simulate(ticks, alt, mode)[1]
            assert steps[:i] == after[:i]
            if not due:
                assert after[i] == steps[i]


def test_invalid_options_or_fictitious_receipts():
    for clocks, truth, mode, err in (
        ([60], [False], "replace-1", 2),
        ([61, 60], [True] * 2, "skip-1", 0),
        ([60], [True], "replace-0", 0),
        ([60], [], "early-4", 0),
    ):
        with pytest.raises((ValueError, RuntimeError)):
            scores.simulate(clocks, truth, mode, err)


def test_preregistered_selection_and_malformed_ledgers():
    assert replay.LOCKED == checker.LIMITED == ("original", "replace-1", "skip-1")
    assert rebuild.BEFORE == replay.PRIOR
    assert checker.PLAN == replay.PLAN
    assert set(checker.STYLES) == set(scores.RULES)
    with pytest.raises((ValueError, RuntimeError)):
        checker.split_rows(bytes([2]) * 19)
    with pytest.raises((ValueError, RuntimeError)):
        checker.split_rows(b"a")
    with pytest.raises((ValueError, RuntimeError)):
        checker.split_rows(bytes(20))
