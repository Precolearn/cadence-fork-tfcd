"""Reject leaked feedback, future label access, ledger resets and credit from hypothetical actions."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from fractions import Fraction
from itertools import product

import check_correction_clock as independent
import learned_correction_book as book
import learned_correction_eval as source

ESTIMATE = [[7, 8]] * 16


@pytest.mark.parametrize("phase", range(4))
def test_cost(phase):
    qi = source.plan(7003, phase)
    assert qi.sum() == 248 and not qi[676:].any()
    assert qi[:64].all() and qi[phase:676:4].all()
    assert np.count_nonzero(qi[64:676]) == 184


@pytest.mark.parametrize("age", range(1, 10))
def test_stop_for_reserved_loss(age):
    c = book.Book("L", ESTIMATE)
    first = c.preview((100, 4, 1, 0, 1, 5))
    assert first[-1] == 1
    c.issue(first)
    posted = []

    def read(t, sent):
        posted.append((t, sent))
        return True

    c.mature(100 + age, read)
    assert posted == ([(100, 1)] if age >= 5 else [])
    again = c.preview((100 + age, 10, 1, 0, 1, 5))
    assert again[-1] == int(age >= 5) and again[11] == int(age >= 5)


def test_single_person_cannot_spend_someone_elses_credit():
    state = book.Book("L", ESTIMATE)
    state.issue(state.preview((80, 2, 1, 0, 1, 2)))
    state.mature(85, lambda _t, _s: True)
    state.issue(state.preview((88, 4, 1, 0, 1, 2)))
    state.mature(93, lambda _t, _s: False)
    assert state.credit[0] == 0 and state.credit[4] == -1
    assert state.preview((96, 4, 1, 0, 1, 3))[-2] == 3
    assert state.preview((96, 2, 1, 0, 1, 3))[-2] == 5


def test_no_feedback_from_unissued_proposal():
    opt = [[0, 9]] * 16
    for rule in "LFMB":
        c = book.Book(rule, opt)
        c.issue(c.preview((80, 2, 0, 0, 1, 4)))
        assert c.spent == 0
        c.mature(85, lambda _t, sent: sent == 1)
        assert c.history == ([(4, 1)] if rule == "B" else [])
        assert not any(c.credit)


@pytest.mark.parametrize("rule", "LKMFBRUG")
def test_posterior(rule):
    past = [(0, 0), (1, 1), (1, 1), (2, 0)]
    for cell in range(4):
        n, s, a, b = book.probability(past, ESTIMATE, cell, rule)
        assert (n, s, a, b) == independent.estimate(ESTIMATE, past, cell, rule)
        assert Fraction(a, b) == (4 * Fraction(8, 10) + s) / (4 + n)
        if rule == "M" and cell == 1:
            assert (n, s) == (2, 1)
        if rule == "L" and cell == 1:
            assert (n, s) == (2, 2)


@pytest.mark.parametrize("step", (1, 3, 4, 5, 9))
@pytest.mark.parametrize("rule", "LFM")
def test_exhaustive_short_stream(step, rule):
    for events in product((0, 1), repeat=6):
        state = book.Book(rule, ESTIMATE)
        actual = [0, 0, 0]
        for j, y in enumerate(events):
            t = 80 + step * j
            p = 1 + j % 2

            def received(i, chosen, limit=t, path=events):
                assert i + 4 < limit
                return int(chosen == path[(i - 80) // step])

            state.mature(t, received)
            a = state.preview((t, p, 1, 0, 1, j % 3))
            assert actual[0] >= a[8] and actual[p] >= a[9] - a[10]
            state.issue(a)
            if a[-1]:
                actual[0] += 2 * y - 1
                actual[p] += 2 * y - 1
            assert min(actual) >= -1
        state.mature(680, lambda i, s, path=events: s == path[(i - 80) // step])
        assert state.credit[:3] == actual and not any(state.open)


@pytest.mark.parametrize("origin", [64, 80, 134, 161, 254, 436, 566, 614, 675])
def test_prefix_has_no_current_or_future_mark(origin):
    rng = np.random.default_rng([origin, 42])
    x = rng.random((680, 4))
    y = rng.integers(0, 2, 680)
    ask = source.plan(origin, 3)
    shared = rng.integers(0, 2, (2, 680))
    coin = rng.integers(0, 2, 680)
    who = np.ones(680, int)
    old = source.episode(x, y, who, shared, ask, coin)
    y[origin - 4 :] ^= 1
    changed = source.episode(x, y, who, shared, ask, coin)
    assert np.array_equal(old[: origin + 1, :-1], changed[: origin + 1, :-1])
    y[~ask] ^= 1
    assert np.array_equal(changed, source.episode(x, y, who, shared, ask, coin))


def test_exchange_forks_do_not_mutate_the_observed_history():
    s = book.Book("L", ESTIMATE)
    e = [(70 + 5 * j, 1, 0, 0, 1, 4) for j in range(12)]
    d = s.preview(e[0])
    assert book.fork(s, 0, e, lambda _i, a: a == 0, d) == [-1, -1, 0, 0, 0]
    assert s.preview(e[0]) == d and not s.history and not s.queue and s.spent == 0
