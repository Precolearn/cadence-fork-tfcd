"""Counterexamples for mistaken rejection, lookahead and one corrupted reply."""

import sys
from itertools import combinations_with_replacement, product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_context_set as independent
from context_set_scores import consensus, separation


@pytest.mark.parametrize("length", range(1, 7))
@pytest.mark.parametrize("allowance", range(3))
def test_disjoint_prefix(length, allowance):
    domain = list(product(range(2), repeat=length))
    neighbors = {
        x: {w for w in domain if sum(u != v for u, v in zip(x, w, strict=True)) <= allowance}
        for x in domain
    }
    for a, b in combinations_with_replacement(domain, 2):
        d = sum(x != y for x, y in zip(a, b, strict=True))
        assert bool(neighbors[a] & neighbors[b]) == (d <= 2 * allowance)
        if a != b:
            answer = separation(np.asarray([a, b]), allowance)
            assert answer[2:4] == [1, int(d <= 2 * allowance)]
            if d > 2 * allowance:
                stop = answer[-1]
                changes = [int(x != y) for x, y in zip(a, b, strict=True)]
                assert sum(changes[: stop - 1]) == 2 * allowance
                assert sum(changes[:stop]) == 2 * allowance + 1


@pytest.mark.parametrize("allowance", [0, 1, 2])
def test_error_histories(allowance):
    histories = np.asarray(list(product((0, 1), repeat=5)))
    bank = histories[[3, 3, 7, 19, 24, 31]]
    answer, drop = consensus(bank, histories, allowance)
    maps = [bytes(map(int, k)) for k in bank]
    for row, prefix in enumerate(histories):
        votes, rejected = independent.replay(maps, prefix.tolist(), allowance)
        assert answer[row].tolist() == votes
        assert int(drop[row]) == rejected
        if min((bank != prefix).sum(1)) <= allowance:
            assert not rejected
            for test in bank:
                if (test != prefix).sum() <= allowance:
                    assert np.all((answer[row] == test) | (answer[row] == -1))


def test_first_bad_report_cannot_select_true_rule():
    bank = np.array([[0, 0, 0, 0], [1, 1, 1, 1]])
    shown = np.array([[1, 0, 0, 0], [1, 0, 0, 1]])
    ans, cleared = consensus(bank, shown, 1)
    assert ans.tolist() == [[-1, -1, -1, 0]] * 2
    assert cleared.tolist() == [0, 4]
    assert separation(bank) == [2, 2, 1, 0, 3]


def test_all_candidates_wrong_even_with_truthful_reports():
    votes = np.array([[1, 0, 0, 0], [1, 0, 0, 0]])
    answer, end = consensus(votes, np.zeros((1, 4), int), 0)
    assert answer.tolist() == [[1, -2, -2, -2]] and end.tolist() == [1]
    assert separation(votes) == [2, 1, 0, 0, 0]


@pytest.mark.parametrize("x,y", [([[2]], [[1]]), ([[1]], [[2]]), ([[0, 1]], [[1]]), ([], [])])
def test_invalid_input(x, y):
    with pytest.raises(RuntimeError, match="not binary"):
        consensus(np.asarray(x), np.asarray(y), 1)
