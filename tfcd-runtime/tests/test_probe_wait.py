"""Probe timing and budget, diagnostic eligibility, held-out decisions and score vetoes."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_probe_wait as verify
import check_probe_wait_clock as audit
import probe_wait_eval as source
import probe_wait_scores as score

from tfcd.artifacts import fixture


@pytest.mark.parametrize("batch", [0, 1])
@pytest.mark.parametrize("k", [0, 1, 2, 3, 62, 77, 148, 185, 224, 263, 314, 319])
def test_two_world_draws(batch, k):
    data = fixture()
    p, i, y, slots = audit.trial(batch, k, data[1])
    assert source.TRIALS[k][:2] == (p, i)
    _, _, target, _, anchors = source.setting(source.SETS[batch], source.TRIALS[k], data)
    assert y == target.tolist() and slots == anchors.tolist()


@pytest.mark.parametrize("issued", [False, True])
@pytest.mark.parametrize("correct", [False, True])
@pytest.mark.parametrize("prior", [-4, -3, -2, -1, 1, 2, 3])
def test_evidence_has_arrived(issued, correct, prior):
    ask = np.zeros((1, 1, 8, 104), bool)
    hit = np.zeros((1, 1, 8, 100), bool)
    ask[..., 4] = issued
    hit[..., 4] = correct
    ask[..., 4 + prior] = True
    active = score.change(ask, hit)[0, 0]
    expected = 20 if issued and not correct else 0
    assert active.sum(1).tolist() == [
        0,
        20,
        0,
        20,
        expected,
        expected,
        int(bool(expected)),
        expected * int(-3 <= prior < 0),
    ]
    assert not active[2:, :5].any() and not active[:, 25:].any()
    assert active[6, 5] == bool(expected)


def test_identical_public_prefix_excludes_current_delivery():
    a = bytearray(680)
    a[155] = 2
    a[156] = 2
    a[160] = 8
    known = audit.record(a, 160)
    assert known[4] == 1 and not known[9]
    a[160] |= 224
    a[161:] = bytes([255] * 519)
    assert audit.record(a, 160) == known


def test_early_select_cannot_see_future_benefits():
    obs = np.zeros((8, 24, 11), int)
    obs[4, 3:, 10] = 1
    obs[4, 4:, 9] = 1
    obs[5, 16:, 10] = 1
    odds = np.ones((25, 5, 4, 2), int)
    odds[2, 0] = [[1, 4], [2, 9], [1, 9], [1, 2]]
    take, alarm = score.picks(obs, odds)
    assert take.tolist() == [-1] * 4 + [3, -1, -1, -1]
    assert alarm.tolist() == [-1] * 4 + [4, -1, -1, -1]
    assert verify.selected(obs, odds)["forecast"] == [(4, 3, 0)]
    odds[2, 0, 1, 0] = 1
    assert max(score.picks(obs, odds)[0]) < 0
    assert not verify.selected(obs, odds)["forecast"]


@pytest.mark.parametrize("n", [0, 1, 4])
def test_counts_and_causal_split(n):
    a = np.zeros((n, 5, 8, 6), int)
    a[:, :, 2, 5] = -1
    a[:, :, 3, 5] = 4
    a[:, :, 4, 5] = 12
    v = np.zeros((n, 8, 100), "u1")
    g = np.zeros((n, 3), int)
    w = score.panel(a, v, g)
    assert w["parts"] == [-n, 5 * n, 8 * n] and w["advance"] == bool(n)
    a[:, :, 4, 4] = -2
    assert not score.panel(a, v, g)["advance"]
    a[:, :, 4, 4] = -1
    a[:, :, 5, 5] = 12
    assert not score.panel(a, v, g)["advance"]


@pytest.mark.parametrize("offset", [0, 1, 3, 4, 5, 24, 25, 99])
def test_clock_rejects_wrong_duration(offset):
    # C lasts 20 ticks. W starts after the origin's receipt and ends before tick 25.
    schedule = [t for t in range(676) if t < 64 or t % 4 == 0]
    base = bytes(2 * int(j in schedule) + 96 * int(j - 4 in schedule) for j in range(680))
    s = 100
    start = audit.clock(base[:s], 0, 0, [0] * 680, (0, 217, -1), 0, None)
    paths = [bytearray(base[s : s + 100]) for _ in range(8)]
    for j in range(20):
        paths[1][j] |= 4
        paths[3][j + 5] |= 4
    audit.replay(base, paths, s, 0, [0] * 680, start)
    paths[3][offset] ^= 4
    with pytest.raises(ValueError):
        audit.replay(base, paths, s, 0, [0] * 680, start)
