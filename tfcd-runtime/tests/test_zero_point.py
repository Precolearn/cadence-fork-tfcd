"""Pin zero-credit evidence, clipping and the alternate directional counter."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_zero_point import POLICIES, simulate
from check_zero_replay import NEW as INPUT_SEEDS
from zero_point_eval import NEW
from zero_point_scores import NAMES, SEEDS, diagnose, play


def observations(votes, h=True, w=False):
    return [(v, h, w, True, False) for v in votes]


def test_repeated_losses_can_switch_even_after_stopping():
    votes = [1, 1, -1, -1, 1]
    arr = np.zeros((1, 5, 620), np.uint8)
    arr[0, 0, :5] = 1
    arr[0, 4, :5] = [1, 1, 0, 0, 1]
    _, marks, _, _ = simulate(arr, np.zeros((1, 620), bool))
    assert list(play(observations(votes), "two")[0]) == marks[0, 1].tolist() == [0, 0, 3, 1, 0]


@pytest.mark.parametrize("seed", range(10))
def test_mixed_lengths_and_alarms_against_batched_receipts(seed):
    g = np.random.default_rng(seed)
    streams = g.integers(0, 2, (6, 5, 620), dtype=np.uint8)
    streams[0, 0] = streams[0, 1]
    streams[1, 0] = 1 - streams[1, 1]
    remote = g.integers(0, 2, (6, 620)).astype(bool)
    n, paths, stats, diagnostic = simulate(streams, remote)
    assert list(NAMES) == POLICIES
    for i, (a, k, w, h, y) in enumerate(streams.tolist()):
        items = [
            (
                1 if a[t] == y[t] else -1,
                a[t] == h[t],
                a[t] == w[t],
                bool(remote[i, t]),
                a[(t + 310) % 620] == h[(t + 310) % 620],
            )
            for t in range(620)
            if a[t] != k[t]
        ]
        assert n[i] == len(items)
        for j, key in enumerate(NAMES):
            marks, detail = play(items, key)
            assert list(marks) == paths[i, j, : n[i]].tolist()
            assert detail == stats[i, j].tolist()
            if key == "two":
                assert diagnose(items, marks) == diagnostic[i].tolist()


@pytest.mark.parametrize("name", NAMES)
def test_no_current_reward_and_prefix_floor(name):
    history = observations([1, 1, 1, 1, -1, -1, -1, 1] * 4)
    reference = play(history, name)[0]
    paid = 0
    for j, (v, h, w, r, f) in enumerate(history):
        alternative = [*history[:j], (-v, h, w, r, f)]
        assert play(alternative, name)[0] == reference[: j + 1]
        if reference[j] & 2:
            paid += v
        assert paid >= -1
    assert paid == play(history, name)[1][0]


def test_short_gate_only_at_zero():
    stream = observations([1, 1, 1]) + observations([-1, 1], False)
    assert list(play(stream, "short")[0]) == [0, 0, 3, 3, 1]
    assert list(play(stream, "all_short")[0]) == [0, 0, 3, 1, 1]
    assert list(play(stream, "reset4")[0]) == [0] * 5
    assert list(play(stream, "reset2")[0]) == [0, 0, 3, 3, 0]


def test_no_next_opportunity_cannot_count_as_wrong():
    items = observations([1] * 6)
    assert diagnose(items, play(items, "two")[0])[4:] == [[1, 1], [1, 1], [0, 0]]
    more = items + observations([-1, 1, -1])
    assert diagnose(more, play(more, "two")[0])[-1] == [1, 0]


def test_independent_draws():
    assert len(set(SEEDS)) == 1544
    assert list(NEW) == INPUT_SEEDS
