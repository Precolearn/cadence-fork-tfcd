"""Clocked callback tests that separate the easy ranking from a fast action receipt."""

import hashlib
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_early_settlement as other
import early_settlement_scores as study
from settlement_order_scores import predictions, settle


def play(gains, b=4, newest=True):
    seen = set()
    _, _, target = settle(gains, 1, False)

    def reply(t, j):
        assert j not in seen and 1 <= t - j <= 5 and target[j]
        seen.add(j)
        return int(gains[j] > 0)

    moves, trace = study.operate([x != 0 for x in gains], reply, b, newest)
    assert moves == [int(x != 0) for x in target]
    assert max(Counter(x[0] for x in trace).values(), default=0) <= b
    return trace


@pytest.mark.parametrize("n", range(8))
def test_subset_minimum_and_independent_replay(n):
    for reward in product((0, 1, -1), repeat=n):
        diff = sum(int(v != 0) << i for i, v in enumerate(reward))
        lost = sum(int(v == 1) << i for i, v in enumerate(reward))
        a, b = hashlib.sha256(), hashlib.sha256()
        assert study.inspect(reward, a) == other.stats(n, diff, lost, b)
        assert a.digest() == b.digest()


def test_same_visible_wins_require_opposite_questions_to_match_hindsight():
    for third, last, new, old in [(1, -1, 4, 3), (-1, 1, 3, 4)]:
        gains = [1, 1, third, last, 1]
        a, b = play(gains), play(gains, newest=False)
        assert a[:2] == b[:2] == [(1, 0, 1, 1), (2, 1, 1, 1)]
        assert (len(a), len(b)) == (new, old)
        assert len(study.lower_price(gains, [1] * 5)) == 3


@pytest.mark.parametrize(
    ("gains", "newest"),
    [
        ((1, 1, 1, 1, 0, -1, -1, -1, -1, 1), True),
        ((1, 1, 1, 1, -1, -1, -1, 1, 1), False),
    ],
)
def test_four_votes_really_can_be_due_on_one_tick(gains, newest):
    assert sum(t == len(gains) - 1 for t, *_ in play(gains, 4, newest)) == 4
    for b in (1, 2, 3):
        play(gains, b, newest)


@pytest.mark.parametrize("b", (1, 2, 3, 4))
@pytest.mark.parametrize("newest", [True, False])
def test_unsolicited_answers_and_future_disputes_are_not_visible(b, newest):
    gains = [1, 1, 1, 1, 0, 1, 1, -1, 0, -1, 1, 1, -1, 1, 0, 1, -1, -1, 1, -1]
    a = play(gains, b, newest)
    target = settle(gains, 1, False)[2]
    for i, g in enumerate(gains):
        change = gains.copy()
        change[i] = -g if g else 1
        j = next((t for t, k, _, _ in a if k == i), i + 5)
        if not g:
            j = i
        other_log = play(change, b, newest)
        assert [e for e in a if e[0] < j] == [e for e in other_log if e[0] < j]
        assert [bool(z) for z in target[:j]] == [bool(z) for z in settle(change, 1, False)[2][:j]]


def test_last_available_question_and_free_expiry():
    assert play([1]) == []
    assert play([1, 0, 0, 0, 1]) == [(4, 0, 1, 1)]
    assert play([1, 0, 0, 0, 0, 1]) == []


def test_opening_loss_cannot_be_inferred_at_second_dispute():
    for v in (-1, 1):
        assert play([v, 1], 1) == [(1, 0, int(v == 1), 1)]


@pytest.mark.parametrize("j", range(20, 35))
def test_paid_evidence_never_advances_ranking_clock(j):
    y = [q % 2 for q in range(40)]
    opts = [y.copy(), [1 - v for v in y], [0] * 40]
    a = predictions(y, opts, opts[0])[0][1]
    y[j] ^= 1
    b = predictions(y, opts, opts[0])[0][1]
    assert a[: j - 15] == b[: j - 15]


def test_latest_first_is_not_a_pointwise_minimum():
    report = json.loads((study.ROOT / "research/evidence/early-settlement.json").read_bytes())
    assert report["protocol"] == study.PLAN
    v = [g["groups"]["native/all/file"] for g in report["cells"].values()]
    assert sum(g["sums"]["fast"] for g in v) == 4930
    assert [sum(g["paid"][name]["asked"] for g in v) for name in study.METHODS] == [
        4855,
        4855,
        3901,
        4244,
        3635,
        4175,
        3619,
        3891,
        8623,
        3615,
    ]
    assert sum(g["paid"]["new4"]["old_wins"] for g in v) == 1
