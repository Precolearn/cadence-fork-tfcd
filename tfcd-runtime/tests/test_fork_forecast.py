"""Test informative timing, blinded folds, budget reconstruction, vetoes and paired worlds."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from fractions import Fraction

import check_fork_clock as clock
import check_fork_forecast as audit
import fork_forecast_eval as source
import fork_forecast_fit as fit
import fork_forecast_metrics as measure
import fork_forecast_scores as score

from tfcd.artifacts import fixture


@pytest.mark.parametrize("k", range(16))
def test_same_cutoff(k):
    z = fixture()[1]
    phase, i = divmod(k * 7 % 80, 20)
    slots = source.anchors(phase, i)
    assert ((slots[:16] - np.arange(96, 576, 30)) // 30 == 0).all()
    assert np.array_equal(slots[16:20], [160, 300, 420, 560])
    worlds = []
    for w, name in enumerate(source.WORLDS):
        y = source.world(phase, i, name, z[i])
        a, b, c, d = clock.scenario((phase * 20 + i) * 4 + w, z)
        assert (a, b) == (phase, i) and c == y.tolist() and d == slots.tolist()
        worlds.append(y)
    assert np.all(np.array(worlds)[:, :160] == worlds[0][:160])
    assert np.array_equal(worlds[1][:172], worlds[2][:172])
    assert worlds[1][172] != worlds[2][172]


@pytest.mark.parametrize("age", [1, 2, 3, 4, 5, 6, 10, 12, 13, 36, 37, 41])
def test_flow_of_time(age):
    t = 170
    v = np.zeros(680, "u1")
    v[t - age] = 2
    v[t] = 24
    a = fit.visible(v[:t], 1, 1)
    assert a == clock.record(v.tobytes(), t)
    assert a[4] == int(5 <= age <= 12) and a[5] == int(5 <= age <= 36)
    assert a[6] == int(age <= 4)
    v[t] |= 224
    v[t + 1 :] = 255
    assert a == clock.record(v.tobytes(), t)
    v[t - age + 4] |= 64
    assert fit.visible(v[:t], 1, 1)[5] == 0


@pytest.mark.parametrize("phase", range(4))
def test_always_failing_never_runs_out_of_regular_checks(phase):
    regular = [t for t in range(676) if t < 64 or t % 4 == phase]
    extra = [j for j in range(64, 676) if j not in regular][:31]
    z = bytes(
        2 * int(t < 676 and (t in regular or t in extra))
        + 32 * int(t >= 4 and (t - 4 in regular or t - 4 in extra))
        for t in range(680)
    )
    n, left, _ = clock.clock(z, 0, phase, [1] * 680, (0, 217, -1), 0, None)
    assert n == 248 and not left
    broken = bytearray(z)
    broken[672 + phase] ^= 2
    with pytest.raises(ValueError):
        clock.clock(broken, 0, phase, [1] * 680, (0, 217, -1), 0, None)


def test_refuse_test_owners():
    with pytest.raises(RuntimeError, match="training owner"):
        fit.train_targets(None, None, [4], None)


def test_changes_after_cutoff_do_not_train():
    t = np.zeros((320, 24, 5, 100), "u1")
    z = fixture()[1]
    raw = np.zeros((320, 680), "u1")
    original = fit.fit(raw, t, z)
    t.reshape(40, 2, 4, 24, 5, 100)[:, 1] = 255
    t[:, 16:] = 255
    assert fit.fit(raw, t, z) == original
    t[0, 3, 2, 0] ^= 3
    assert fit.fit(raw, t, z) != original


@pytest.mark.parametrize("n", range(1, 8))
def test_pool_and_thresholds(n):
    rng = np.random.default_rng(n)
    events = rng.integers(2, size=(n, 5, 4))
    events[:, :, 3] = rng.integers(-20, 20, size=(n, 5))
    cells = rng.integers(3, size=n)
    values = fit.table(fit.parameters(cells, events))
    for k in range(4):
        for j, nums in enumerate(values[k + 1]):
            for b, (p, q) in enumerate(nums):
                base = Fraction(int(events[:, j, b].sum()) + int(b < 3), n + 2 * int(b < 3))
                prior = (base * 8 + int(events[cells == k, j, b].sum())) / (8 + int(np.sum(cells == k)))
                assert prior == Fraction(int(p), int(q))
            current = nums[:, 0] / nums[:, 1]
            assert audit.ready(nums) == (
                current[0] >= 0.25 and current[1] > current[2] and current[3] > 0
            )


def test_quotas_and_no_credit_from_shadow():
    probs = np.zeros((2, 16, 2, 4), float)
    probs[0, 2:, 0] = [0.25, 0.6, 0.1, 4]
    probs[1, :, 0] = [0.3, 0.5, 0.5, 2]
    selection = score.choose(probs, np.zeros((2, 16), bool), np.array([3, 7]))
    assert selection["both"].tolist() == [2, -1]
    assert selection["risk"].tolist() == [2, 0]
    effects = np.zeros((2, 16, 5, 6), int)
    effects[0, 2, 2] = [0, 4, 0, 0, -2, -8]
    effects[0, 2, 0, 0] = 1
    effects[0, 3:, 2, 5] = 100
    panel = score.policy(
        effects, selection["both"], np.array([[0, 1, 0], [2, 3, 2]]), np.ones((2, 16), int) * 100
    )
    assert panel["chosen"] == 1 and panel["metrics"] == [-1, 4, 0, 0, -8, -2, 0, 1, 0, 1]


def test_no_score_is_absolute():
    with pytest.raises(RuntimeError):
        score.loss(np.ones(1, bool), np.array([1.0]))
    result = score.loss(np.array([False, True]), np.array([0.5, 0.5]))
    assert result == [0.25, round(np.log(2), 9)]


@pytest.mark.parametrize("bit", [0, 1, 2, 5, 6, 7])
def test_clock_rejects_changes(bit):
    base = bytearray(128)
    # t=0..63 always queried. Stop immediately before any extra request.
    base[:64] = bytes([2] * 4 + [98] * 60)
    assert clock.clock(base[:64], 0, 0, [0] * 64, (0, 217, -1), 0, None)[:2] == (64, 153)
    base[12] ^= 1 << bit
    with pytest.raises(ValueError):
        clock.clock(base[:64], 0, 0, [0] * 64, (0, 217, -1), 0, None)


def test_low_prefix_includes_stopping_at_zero():
    gain = np.zeros((5, 100), "u1")
    gain[2, 0] = 1
    gain[2, 1] = 1
    assert clock.measures(gain, [0] * 100)[0, 2, 4] == -2
    assert not measure.bit(gain, 6).any()
