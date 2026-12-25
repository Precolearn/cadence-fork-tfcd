"""The donor side alone determines the table. Transfer is always evaluated on a fresh history."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_choice_transfer import alternate, derive, enumerate_tables, raw_actions
from choice_transfer_eval import band, decisions, fit, frontier, shifted, tabulate


def test_bands_are_half_open_and_bounded():
    assert [band(v) for v in (0, 499999, 500000, 2999999, 3000000, 5000000)] == [0, 0, 1, 5, 6, 6]


def test_no_evidence_always_defaults_to_local():
    grid = np.zeros((7, 7), dtype=int)
    assert frontier(grid) == [-1] * 7
    grid[2, 2] = 1
    assert frontier(grid) == [-1, -1, 2, 2, 2, 2, 2]
    grid[4, 2] = -1
    assert frontier(grid) == [-1] * 7


@pytest.mark.parametrize("seed", [8, 71, 811])
def test_dp_max_and_tie_break_match_exhaustive_search(seed):
    cuboid = np.random.default_rng(seed).integers(-2, 3, size=(32, 7, 7))
    assert [frontier(z) for z in cuboid] == enumerate_tables(cuboid)


def test_labeled_training_only_counts_post_warmup_disputes():
    a_win = (1, 1, 0, 0, 0, 1400000, 320000, 2)
    h_win = (1, 0, 1, 1, 0, 800000, 1200000, -3)
    agree = (1, 1, 1, 1, 0, 300000, 2900000, 0)
    source = [h_win] * 60 + [a_win, a_win, agree, h_win]
    box = np.zeros((7, 7, 7), dtype=int)
    tabulate(source, box)
    assert box[5, 2, 0] == 2 and box[0, 1, 2] == -1
    assert np.abs(box).sum() == 3
    assert fit(box) == derive([source])


def test_current_and_future_labels_do_not_enter_choices():
    # The first two observations are forced to H. There is no usable evidence at step two.
    early = [(1, 0, 0, 0, 0, 1, 1, 0)] * 2
    later = [(1, 1, 0, 0, 0, 900000, 300000, 0)] * 5
    table = fit(np.zeros((7, 7, 7), dtype=int))
    labels = early + later
    altered = early + [(0, *row[1:]) for row in later]
    a = list(decisions(labels, [1] * 7, [1] * 7, table))
    b = list(decisions(altered, [1] * 7, [1] * 7, table))
    assert a[:3] == b[:3]
    assert a[0][8:] == a[1][8:] == (0, 0, 0, 0)
    assert a[2][8:] == (1, 1, 0, 0)
    assert a[3][8:] == (1, 1, 1, 1)
    assert b[3][8:] == (1, 1, 0, 0)


def test_independent_rolling_windows_and_transfer_decisions():
    rng = np.random.default_rng(8952)
    table = fit(rng.integers(-2, 3, size=(7, 7, 7)))
    x = []
    score = []
    for t in range(680):
        y, a, h, k, large = map(int, rng.integers(2, size=5))
        if t < 2:
            a = h
        u, v = map(int, rng.integers(4000000, size=2))
        x.append((y, a, h, k, large, u, v, sum(score[-3:])))
        if t >= 2:
            score.append(int(a == y) - int(h == y))
    c, m = [bytes(rng.integers(2, size=680, dtype=np.uint8)) for _ in range(2)]
    assert np.array_equal(raw_actions(x, c, m, table), list(decisions(x, c, m, table)))


def test_unknown_cuts_only_change_scoring_and_next_feedback():
    y = np.zeros(680, dtype=int)
    starts = [144, 316, 411, 571]
    changed = shifted(y, starts)
    assert np.array_equal(changed, alternate(y, starts))
    assert changed[[143, 144, 315, 316, 410, 411, 570, 571]].tolist() == [0, 1, 1, 0, 0, 1, 1, 0]
    assert not y.any()
