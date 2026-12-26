"""Test the conditioning direction, arrival clock and exact crossing risks."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import itertools

import check_reported_pass as alt
import reported_pass_eval as rule
import reported_pass_scores as scoring


@pytest.mark.parametrize("p,rho", list(itertools.product([1, 5], [0, 3, 6, 10])))
def test_probabilities(p, rho):
    a, b = rule.limits(p, rho)
    assert b == p * p * 10 + rho * p * (100 - p)
    assert p * p * 10 <= b <= a
    assert (1 + 100000 // b) * b + 100000 - b <= 200000
    assert ((100000 // b) + 2) * b + 100000 - b > 200000


@pytest.mark.parametrize("p,rho,block", list(itertools.product([1, 5], [0, 3, 6, 10], [1, 4])))
def test_check_all_histories_up_to_four(p, rho, block):
    for combo in itertools.product(range(8), repeat=4):
        stamps, counts = rule.alerts(p, rho, block, 6, bytes(combo))
        r, a, b = [
            sum(1 << j for j, v in enumerate(combo) if bool(v & mask) == (mask == 4))
            for mask in (4, 2, 1)
        ]
        want, why = alt.inspect(r, a, b, 4, 6, p, rho, block)
        assert stamps == why and counts == want


@pytest.mark.parametrize("n", [3, 4, 5, 16, 32, 72, 120])
def test_elapsed(n):
    gen = np.random.default_rng(n)
    for _ in range(10):
        bits = bytes(gen.integers(0, 8, size=n, dtype="u1"))
        got, counts = rule.alerts(5, 3, 4, n + 4, bits)
        r, a, b = [
            sum(1 << j for j, v in enumerate(bits) if bool(v & mask) == (mask == 4)) for mask in (4, 2, 1)
        ]
        want, when = alt.inspect(r, a, b, n, n + 4, 5, 3, 4)
        assert got == when
        assert counts == want


@pytest.mark.parametrize("n,block", [(16, 1), (16, 4), (32, 4), (32, 1), (120, 1), (120, 4)])
def test_null_risk(n, block):
    pair = 604
    data = alt.finite(n, block, pair)
    assert rule.bad_condition(n, pair, block) == data[0]
    if n == 16:
        assert data[1] == rule.all_bad(n, pair, block, False)
        assert data[2] == rule.all_bad(n, pair, block, True)
        if block == 1:
            assert data[1] == data[2]
        else:
            assert data[1] > data[2]


def test_base_rate():
    # Correct actor. Only the audits err on the first and last calls.
    t, c = rule.alerts(1, 6, 1, 16, bytes([7] + [4] * 14 + [7]))
    assert c[:4] == [2, 2, 16, 16]
    assert t[1] == 15 and t[4] == -1 and t[2] == -1


def test_no_negative():
    signals, c = rule.alerts(1, 6, 1, 16, bytes([4] * 16))
    assert signals == [-1] * 10 and c[:2] == [0, 0]


def test_common_faults_cancel():
    draws = np.full((8, 3), 9999)
    draws[0, 0] = 0
    assert scoring.errors(draws, 1, 10, 4) == bytes([3] * 4 + [0] * 28)
    assert scoring.errors(draws, 1, 0, 4) == bytes([2] * 4 + [0] * 28)


@pytest.mark.parametrize("delay,place", [(0, 4), (7, 4), (8, 5), (15, 5), (16, 6), (31, 6), (32, 7)])
def test_delay(delay, place):
    out = [0] * 9
    scoring.summarize(out, 5 + delay, 5, 5)
    assert out[place] == 1 and out[0] == 1 and not any(out[4:place]) and out[7] == (place == 7)


@pytest.mark.parametrize("k,j", [(None, 4), (3, 5), (8, 6), (4, 7), (0, 7)])
def test_pending(k, j):
    a = bytes([1] * 12)
    b = bytearray(a)
    if k is not None:
        b[k] = 0
    observed, _, proof, c = scoring.prepare((a, b), 4, 0)
    assert len(observed) == 2 and c[1] == 3 and c[2] == 2 and c[j] == 1
    assert proof == (k + 5 if j == 7 else -1)


def test_unanswered_changes_do_not_leak():
    a = bytes([1] * 12)
    pair = scoring.prepare((a, a), 4, 0)
    b = bytes(i % 4 == 0 and i < 8 for i in range(12))
    c = scoring.prepare((a, b), 4, 0)
    assert c[0] == pair[0] and c[2] == -1
    assert c[1] == 1


@pytest.mark.parametrize("n,events,limit", [(0, b"\1", 1000), (4, b"", 0), (1, b"\0", 100000)])
def test_invalid(n, events, limit):
    with pytest.raises(RuntimeError):
        rule.alarm(n, events, limit)


@pytest.mark.parametrize("p,rho", [(0, 0), (1, 9), (5, 11), (6, 3)])
def test_bad_rates(p, rho):
    with pytest.raises(RuntimeError):
        rule.limits(p, rho)


def test_no_eligibility():
    d = [0] * 9
    for tick in [-1, 1, 3, 4, 6]:
        scoring.summarize(d, tick, 2, -1)
    assert d == [4, 0, 1, 3, 0, 0, 0, 0, 1]


def test_observation_seal():
    for early in ([4] * 16, [4, 7] * 8, [7] * 16):
        for tail in ([4] * 32, [7] * 32):
            before, _ = rule.alerts(1, 3, 1, 48, bytes(early))
            after, _ = rule.alerts(1, 3, 1, 48, bytes(early + tail))
            assert [k if k < 16 else -1 for k in after] == before
