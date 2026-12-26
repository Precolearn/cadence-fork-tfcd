"""Cover activation, one-tick visibility, direction changes and personal clocks."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import anchor_return_scores as s
import check_anchor_return as c


@pytest.mark.parametrize("level", (1, 2, 3, 8, 14))
@pytest.mark.parametrize("n", (1, 2, 4, 8))
def test_prefix_extremes(n, level):
    warm = [0, 1] * 18
    for truth in product((0, 1), repeat=n):
        pred = warm + [0] * n
        y = warm + list(truth)
        a = s.monitor(pred, y, level)
        b = c.shifts(np.array(pred), np.array(y), level)
        assert a[:3] == b[:3] and a[3] == b[3].tolist()


@pytest.mark.parametrize("misses", [0, 12, 13, 36])
def test_last_calibration_is_usable(misses):
    x = [0, 1] * 24
    y = [v ^ int(36 - misses <= j < 36) for j, v in enumerate(x)]
    on, hits, ticks, _ = s.monitor(x, y, 3)
    assert on == (misses <= 12) and not ticks and hits == 36 - misses


def test_previously_bad_and_one_direction_do_not_arm():
    x = [0, 1] * 60
    y = [a ^ int(i < 36) for i, a in enumerate(x)]
    assert not s.monitor(x, y, 8)[0]
    assert not s.monitor([1] * 80, [1] * 80, 8)[0]


@pytest.mark.parametrize("level", [1, 8, 14])
def test_label_clock_and_repeated_switches(level):
    v = [0, 1] * 200
    true = [b ^ int(90 <= i < 230) for i, b in enumerate(v)]
    result = s.monitor(v, true, level)
    assert result[2] == [24 + 90 + level, 24 + 230 + level]
    assert result == s.monitor(v, [*true[:-1], 1 - true[-1]], level)


def test_no_future_signal():
    raw = [0, 1] * 80
    y = raw[:]
    for last in (36, 37, 100, 159):
        other = y[:last] + [1 - x for x in y[last:]]
        k = last - 36
        assert s.monitor(raw, y, 1)[3][: k + 1] == s.monitor(raw, other, 1)[3][: k + 1]


@pytest.mark.parametrize("delay", [0, 1, 42, 43])
def test_event_time_convention(delay):
    n = 161
    t = 80 + delay
    state = (True, 27, [t], [int(q >= t) for q in range(60, n)])
    metrics = s.evaluate([0] * (n - 24), [0] * n, state, (80,))
    assert bool(metrics["exact"]) == (1 <= delay <= 42)
    assert metrics["late"] == int(delay == 43)
    assert metrics["miss"] == int(delay == 0)
    assert metrics["extra"] == int(delay == 0)


def test_reset_and_floor_are_independent():
    ids = [1, 3] * 34
    proposal = [1] * 68
    local = [0] * 68
    main, reset = s.leaders([local, proposal], proposal, ids, [64])
    assert main == [1] * 8
    assert reset == [1] * 4 + [0, 0, 1, 1]
    assert s.account([-1, 1, 1, 1, 1, 1, 1, 1], ids[-8:], 1, "one") == [-1, 1, 0, 1, 0, 1, 0, 1]


def test_changed_labels_after_freeze_dont_modify_fixed_predictions():
    rng = np.random.default_rng(202)
    x = rng.normal(size=(160, 4))
    y = rng.integers(0, 2, 160)
    local = np.zeros(160, int)
    local[24] = int(c.forecasts(x, y, local)[0][0])
    a = s.anchors(x, y, local.tolist())
    y[24:] ^= 1
    b = s.anchors(x, y, local.tolist())
    assert a == b and a["hot"] == list(c.forecasts(x, y, local)[0])
