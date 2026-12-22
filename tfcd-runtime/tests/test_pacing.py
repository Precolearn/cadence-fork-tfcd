from fractions import Fraction

import pytest

from tfcd.pacing import TAIL, interval, release


def test_late_and_thresholds():
    assert interval(TAIL) == TAIL and interval(TAIL + 1) == 7_000_000
    assert interval(0) == interval(-1) == 0
    assert release(10, now=lambda: 13, wait=lambda _: pytest.fail()) == 3


@pytest.mark.parametrize("rate", [Fraction(1), Fraction(8, 7), Fraction(7, 8), Fraction(1054, 1000)])
def test_robust_replay_does_not_anticipate_due_dates(rate):
    current = 0
    normal = 0

    def sleep(seconds):
        nonlocal current, normal
        delay = round(seconds * 10**9)
        normal += delay
        current += (delay * rate.numerator + rate.denominator - 1) // rate.denominator

    for n in (25, 100, 500, 1000):
        deadline = n * 10**9
        log = []
        actual = release(deadline, now=lambda: current, adjusted=lambda: normal, wait=sleep, log=log)
        assert 0 <= actual <= 1_142_859 and current == actual + deadline
        assert 0 < len(log) < 32
        assert all(a > 0 and b == interval(a) and b == d for a, b, _, d in log)


def test_do_not_adjust_physical_time_or_hide_a_stall():
    observations = iter([0, 2_000_000_000])
    assert release(10**9, now=lambda: next(observations), wait=lambda _: None) == 10**9
    observations = iter([55, 54])
    with pytest.raises(RuntimeError):
        release(60, now=lambda: next(observations), wait=lambda _: None)
