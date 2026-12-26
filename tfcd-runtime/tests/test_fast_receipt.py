"""Counterexamples and timing checks for noisy early receipts."""

import hashlib
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_fast_receipt as check
import check_fast_receipt_bound as bound
import fast_receipt_scores as study


@pytest.mark.parametrize("n", range(7))
def test_every_disagreement_and_fault(n):
    for path in product((0, 1, -1), repeat=n):
        mask = sum(int(g != 0) << j for j, g in enumerate(path))
        wins = sum(int(g > 0) << j for j, g in enumerate(path))
        a, b = hashlib.sha256(), hashlib.sha256()
        assert study.inspect(path, a) == check.stats(n, mask, wins, b)
        assert a.digest() == b.digest()


@pytest.mark.parametrize(("cap", "order"), study.TRIALS)
def test_all_reachable_states(cap, order):
    count, walk = bound.closure(cap, order)
    saved = json.loads(bound.SAVED.read_bytes())
    assert dict(states=count, **walk) == saved["graphs"][order + str(cap)]
    assert walk["peak"] == cap


def test_keep_single_win_even_if_free_before_next_decision():
    with pytest.raises(ValueError, match="insufficient capacity"):
        bound.closure(3, "near")
    # Starting with six wins, a loss and a gap, forgetting the oldest
    # single win permits only the first three of four requested checks.
    gains = (1, 1, 1, 1, 1, 1, -1, 0, 1, 0)
    done, trace = study.replay(gains, 3, "fresh")
    assert done == [0, 1, 2, 3, 4, 5, 6, 8]
    assert [j for t, j, _, _ in trace if t == 8] == [6]
    assert len(trace) == 8
    assert (5, 4, 1, 0) in trace
    assert check.question(((1,), (), (0,), None), 1, 0, 2, "fresh", 3)[0] == "go"
    assert check.question(((1,), (), (0,), None), 1, 0, 2, "new", 3)[0] == 2


@pytest.mark.parametrize("first", [1, -1])
@pytest.mark.parametrize("flip", [0, 1])
def test_one_split_is_unavoidable(first, flip):
    issued, trace = study.replay((first, -1), 3, "new", flip)
    assert issued == ([0, 1] if first == 1 else [0])
    assert len(trace) == 3
    assert trace[0][2] != trace[1][2]
    assert trace[2][2] == int(first > 0)


def test_correlated_error_is_outside_the_contract():
    # Two false wins hide the first loss and admit a second losing action.
    issued, trace = study.answer([True, True], lambda t, j, charged: 1, 3, "new")
    assert issued == [0, 1] and len(trace) == 2
    assert sum([-1 for _ in issued]) == -2
    assert study.replay((-1, -1), 3, "new")[0] == [0]


def test_no_early_poll_when_there_is_no_later_need():
    assert study.replay((1, 0, 0, 0, 0, 1), 3, "new") == ([0, 5], [])
    assert study.replay((1,), 3, "new") == ([0], [])
    assert study.replay((0,) * 30, 3, "fresh") == ([], [])
    with pytest.raises(RuntimeError, match="room"):
        study.replay((1, 1), 2, "new")


@pytest.mark.parametrize(("cap", "side"), study.TRIALS)
def test_clocks_and_nonanticipation(cap, side):
    g = (1, 1, -1, 1, 1, 0, 1, -1, 1, 1, 1)
    original, ref = study.replay(g, cap, side)
    for change in original:
        revised = list(g)
        revised[change] *= -1
        moves, trace = study.replay(revised, cap, side)
        when = min((t for t, j, _, _ in ref if j == change), default=change + 5)
        assert [k for k in moves if k < when] == [k for k in original if k < when]
        assert [e for e in trace if e[0] < when] == [e for e in ref if e[0] < when]
        assert all(1 <= t - j <= 4 and j in moves for t, j, _, _ in trace)
        assert max(Counter(z[0] for z in trace).values(), default=0) <= cap


def test_cut_off_an_impossible_transcript():
    with pytest.raises(ValueError, match="conflicting"):
        check.question(((0, 1), (1, 0), None, None), 0, 0, 1, "new", 3)
