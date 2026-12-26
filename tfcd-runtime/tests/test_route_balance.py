"""Check that one route cannot steal the other route's scores or a person's credit."""

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_route_balance as c
import route_balance_scores as s


@pytest.mark.parametrize("cut", [0, 1, 2, 35, 36, 40, 127, 238, 239])
@pytest.mark.parametrize("mode", s.POLICIES)
def test_future_report_and_independent_debit(mode, cut):
    rng = np.random.default_rng(502)
    who = rng.integers(1, 10, 240)
    h = rng.integers(0, 2, len(who))
    a = rng.integers(0, 2, len(who))
    flip = (np.arange(len(who)) // 53) % 2
    y = a ^ flip ^ (rng.random(len(a)) < 0.18)

    def run(labels):
        ready, _, ticks, pose = s.monitor(a.tolist(), labels.tolist(), 8)
        assert ready
        result = s.policy(
            mode, a.tolist(), h.tolist(), who.tolist(), labels.tolist(), ready, ticks, pose, flip[36:]
        )
        limits = c.criteria(a, h, labels, who, ticks, pose, flip[36:])[mode]
        assert result == abs(c.debit(limits, h[36:], labels[36:], who[36:], ready)).tolist()
        return result

    z = y.copy()
    z[cut:] ^= 1
    if cut >= 36:
        assert run(y)[: cut - 35] == run(z)[: cut - 35]
    else:
        # Before first choice no action is possible, even if a change prevents activation.
        assert not any(
            s.policy(
                mode, a.tolist(), h.tolist(), who.tolist(), z.tolist(), False, [], [0] * 204, flip[36:]
            )
        )


@pytest.mark.parametrize("k", [0, 1, 49, 50, 99, 999, 10000, 49999, 50000])
def test_integer_discount(k):
    for factor in (98, 90):
        for outcome in (0, 1):
            assert s.push((k, k), outcome, factor) == (
                k * factor // 100 + 1000,
                k * factor // 100 + 1000 * outcome,
            )


@pytest.mark.parametrize("credit", [-1, 0, 1, 5])
def test_strict_threshold(credit):
    for count in (0, 6000, 16000):
        for w in range(0, count + 1, 250):
            n, v = 48000, 15500
            joint = (w + 4000 * Fraction(v + 2000, n + 4000)) / (count + 4000)
            threshold = Fraction(11 if credit > 0 else 13, 20)
            ok = credit >= 0 and joint > threshold
            assert s.accepts((count, w), (n, v), credit, "mixed") == ok
    assert not s.accepts((16000, 10400), (16000, 11000), 0, "mixed")
    assert not s.accepts((16000, 8800), (16000, 9000), 1, "mixed")


def test_last_charge_survives_a_reset():
    a = [1] * 52
    h = [0] * 52
    y = [1] * 36 + [0] + [1] * 15
    who = [1] * 52
    z = s.policy("mixed", a, h, who, y, True, [61], [0] * 16)
    assert z == [True] + [False] * 15
    who[-1] = 2
    assert s.policy("mixed", a, h, who, y, True, [61], [0] * 16)[-1]


def test_no_first_tick_spending_after_reset():
    assert not s.policy("mixed", [1] * 37, [0] * 37, [1] * 37, [1] * 37, True, [60], [1])[0]
    assert s.policy("continuous", [1] * 37, [0] * 37, [1] * 37, [1] * 37, True, [60], [1])[0]


def test_two_routes_are_separate():
    assert not s.policy("streak", [1] * 36 + [0], [0] * 37, [1] * 37, [1] * 37, True, [], [0])[0]


def test_episode_can_lose_accumulated_profit():
    x = s.grade([1] * 9, [1] * 9, [0] * 9, [1] * 9, [1] * 4 + [0] * 5, [1] * 9, [1] * 9, [64])
    stats = dict(zip(s.FIELDS, x, strict=True))
    assert (stats["net"], stats["floor"], stats["episode"]) == (-1, 1, 5)
