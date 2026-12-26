"""No charged questions at the horizon, no discounts from hiding faults."""

import hashlib
import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_owed_check as calendar
import owed_check_scores as study


def gains(s):
    return [{"0": 0, "+": 1, "-": -1}[x] for x in s]


def verify(path):
    mask = sum(int(bool(x)) << i for i, x in enumerate(path))
    wins = sum(int(x > 0) << i for i, x in enumerate(path))
    a, b = hashlib.sha256(), hashlib.sha256()
    assert study.inspect(path, a) == calendar.stats(len(path), mask, wins, b)
    assert a.digest() == b.digest()


@pytest.mark.parametrize("n", range(8))
def test_every_short_adversarial_prefix(n):
    for path in product((0, 1, -1), repeat=n):
        verify(path)


@pytest.mark.parametrize(
    "stream",
    [
        "++++0",
        "++++000+" + "0" * 22,
        "+++++-+++",
        "++++++-0+0",
        "+++++--0+0",
        "-++++",
        "0+++-+00-00",
        "+++++" * 10 + "-----" * 12,
        "++000--+" * 8,
    ],
)
def test_terminal_and_long_runs(stream):
    verify(gains(stream))


@pytest.mark.parametrize(
    "s,cost", [("++++0", 5), ("+++--", 6), ("+++-+", 6), ("++++", 4), ("++++000+" + "0" * 22, 5)]
)
def test_horizon_is_not_a_new_disagreement(s, cost):
    assert len(study.replay(gains(s), "reserve")[1]) == cost


@pytest.mark.parametrize("wait", range(1, 8))
def test_deferred_split_with_or_without_free_confirmation(wait):
    # Two consecutive truths followed by a negative early answer,
    # contradicted on its second paid copy. No third is needed now.
    p = gains("++--" + "0" * (wait - 1) + "+")
    selected, tape = study.replay(p, "reserve", 5)
    assert (3, 2, 0) in tape and (3, 2, 1) in tape
    assert selected == [0, 1, 2, 3]
    assert [t for t, j, b in tape if j == 2] == ([3, 3, 3 + wait] if wait < 4 else [3, 3])
    verify(p)


def test_no_counterfactual_or_future_reads():
    path = gains("++++000+0" + "0" * 5)
    seen = []

    def read(t, j, paid):
        assert t > j and path[j] and paid == (t - j < 5)
        seen.append((t, j, paid))
        return int(path[j] > 0)

    _, tape = study.answer(list(map(bool, path)), read, "reserve")
    assert (7, 2, False) in seen
    assert [t for t, j, _ in tape if j == 2] == [3]
    assert len([x for x in seen if x[2]]) == len(tape)


def test_counterexample_two_consistent_faults_can_authorize_a_second_loss():
    moves, tape = study.answer([True, True], lambda t, j, p: 1, "reserve")
    assert moves == [0, 1] and len(tape) == 2
    assert calendar.perfect(3, 0) == 1


@pytest.mark.parametrize("mode", ["reserve", "positive"])
def test_fault_location_is_a_payment_index(mode):
    v = gains("++++--000+---++++")
    target, plain = study.replay(v, mode)
    for i, entry in enumerate(plain):
        issued, events = study.replay(v, mode, i)
        assert target == issued
        assert events[:i] == plain[:i]
        assert events[i] == (*entry[:2], 1 - entry[2])
        assert max(sum(t == u for u, _, _ in events) for t, _, _ in events) <= 3


def test_reject_a_false_extra_bill():
    with pytest.raises(RuntimeError, match="one-extra prefix"):
        study.audit([0], [(1, 0, 1)] * 4, [(1, 0, 1, 1)])
