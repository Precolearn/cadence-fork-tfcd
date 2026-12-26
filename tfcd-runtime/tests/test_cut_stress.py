"""Check prefix rejection independent of simultaneous failure and signed individual differences."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_cut_stress import NEW, first_veto, panels
from cut_stress_eval import BATCHES, SEEDS
from cut_stress_scores import analyze, midpoint


@pytest.mark.parametrize("m", range(16))
def test_veto_before_end_and_zero_margins(m):
    seeds = [21, 20, 19, 18]
    commands = [[int((m >> i) & 1), int((m >> (3 - i)) & 1)] for i in range(4)]
    raw = []
    controls = []
    for k, (x, y) in zip(seeds, commands, strict=True):
        raw.append((k, [(0.0, 0.25, [-x, 0]), (0.25, 1.0, [0, -y])]))
        entries = [
            (np.array([0.0, 0.25]), np.array([1 - x, 1])),
            (np.array([0.0, 0.25]), np.array([1, 1 - y])),
        ]
        curves = entries + [(np.array([0.0]), np.array([1]))] * 38
        controls.append(([20, 20], curves))
    result = analyze("test", 0.0, 1.0, controls, seeds)
    assert result["veto"] == first_veto(("test", 0.0, 1.0), raw)
    assert bool(result["survive"]) == (m == 0)
    if m:
        k0 = next(j for j, (x, _) in enumerate(commands) if x)
        k1 = next(j for j, (_, y) in enumerate(commands) if y)
        assert result["veto"][:2] == [1 + max(k0, k1), seeds[max(k0, k1)]]


def test_first_full_veto_may_be_distributed():
    rows = [
        (10, [(1.0, 2.0, [0, -1]), (2.0, 3.0, [1, 0])]),
        (11, [(1.0, 2.0, [1, 1]), (2.0, 3.0, [-1, 1])]),
    ]
    assert first_veto(("example", 1.0, 3.0), rows) == [2, 11, [[2.0, 3.0]], [[2.0, 3.0]]]


@pytest.mark.parametrize("count", [1, 63, 64, 65, 128, 512])
def test_prefix_panels_do_not_average_across_individuals(count):
    history = [dict(seed=1000 - i, paired=[[3, -4] + [0] * 18, [2, -2] + [0] * 18]) for i in range(count)]
    data = midpoint(history)
    assert data == panels(history)
    assert len(data) == (count + 63) // 64
    for i, p in enumerate(data):
        n = min(64, count - 64 * i)
        assert p["fixed"] == [-n, -1, 1000 - 64 * i, n, [-4] * n]
        assert p["reversing"] == [0, 0, 1000 - 64 * i, 0, [-2] * n]


def test_all_starts_are_distinct():
    assert list(SEEDS) == NEW
    assert len(set(BATCHES + SEEDS)) == 776


def test_mismatched_draw_count_is_fatal():
    with pytest.raises(RuntimeError, match="batches"):
        analyze("t", 0.0, 1.0, [], [1])
