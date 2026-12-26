"""Check coupled streams, reserve accounting, stopping and repeated looks."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import itertools
from hashlib import sha256

import check_paired_shift as ref
import paired_shift_eval as policy
import paired_shift_scores as data


@pytest.mark.parametrize("block", [1, 2, 4, 8])
@pytest.mark.parametrize("steps", [16, 32, 72, 120])
@pytest.mark.parametrize("restart", [False, True])
def test_first_crossing_and_censored_wait(block, steps, restart):
    assert policy.waiting(steps, block, restart) == ref.fair(steps, block, restart)


def test_every_suffix_agrees():
    for choices in itertools.product((1, 0), repeat=8):
        history = [0, 0, 0, 0] + list(choices) + [1] * 12
        s = policy.Evidence(len(history))
        flags = [[False, False], [False, False]]
        for i, x in enumerate(history):
            assert s.preview(0) == ref.inspect(history[:i], 0, flags, len(history))
            s.after(x)
        assert s.preview(1) == ref.inspect(history, 1, flags, len(history))


def policy_run(outcomes, ban=None):
    n = len(outcomes)
    return list(policy.route([1] * n, [0] * n, ban or [0] * n, outcomes, [0] * n, [0] * n))


@pytest.mark.parametrize("origin", [1, 3, 8, 12, 13, 19, 29, 33])
def test_future_alteration(origin):
    old = [1] * 36
    alt = old[:origin] + [0] * (36 - origin)
    assert policy_run(old)[: origin + 1] == policy_run(alt)[: origin + 1]


def test_restarting_does_not_refresh_personal_credit():
    source = [1] * 12 + [0] + [1] * 24
    picks = policy_run(source)
    assert picks[12][3][3] == 1 and picks[-1][2][3] == 1
    assert not any(k[3][3] for k in picks[13:])


def test_dependent_control():
    assert policy.small(4) == [16, 4, 6, 2, 4, 16]
    assert policy.waiting(120, 1, True)[1] * 50 > 1 << 120
    assert policy.waiting(120, 1, False)[1] * 100 < 1 << 120


def test_changing_truth_does_not_touch_masked_branch():
    n = 33
    r = dict(
        warm=1,
        truth=[0] * n,
        candidate=[1] * n,
        local=[0] * n,
        knn48=[0] * n,
        native=[0] * n,
        changes=[],
        reported=[1] * n,
        forced=[0] * n,
        route=dict(state=[1] * n, use=[0] * n),
    )
    x, y = sha256(), sha256()
    a = data.evaluate(r, x)[0]
    b = data.evaluate({**r, "truth": [1] * n}, y)[0]
    assert x.digest() == y.digest()
    assert a[1, 3, 16] == -20 and b[1, 3, 16] == 0


@pytest.mark.parametrize("skip", [0, 1, 11, 12, 13])
def test_forced_does_not_appear_in_log(skip):
    steps = policy_run([1] * 14, [int(j == skip) for j in range(14)])
    assert len(steps) == 13 and steps[-1][3][3] == 1
    assert not any(r[3][3] or r[0] == skip for r in steps[:-1])
    assert all(row[0] != skip for row in steps)


def test_time_unseen_and_ambiguity():
    gate = policy.Evidence(22)
    assert gate.preview(0) == (0, 0, 0, 0, 0, 0, 0)
    gate.crossed = [True, True]
    assert gate.preview(1)[2] == 0
    run = policy_run([1] * 25)
    assert next(j for j, _, _, p in run if p[3]) == 12
    with pytest.raises(RuntimeError, match="missing binary"):
        policy_run([None])


def test_counter_limits():
    s = policy.Evidence(0)
    with pytest.raises(RuntimeError, match="overrun"):
        s.after(1)
