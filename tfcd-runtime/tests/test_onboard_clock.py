"""The instrumented sender must explicitly finish every sample, even during silence."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import onboard_clock as clock
import onboard_m4 as board

from tfcd import onboard


def fixture():
    valid = np.array([0, 1, 2, 3, 8])
    frames = np.zeros(126, dtype=clock.SPAN)
    frames["due"][:-1] = np.repeat(valid * clock.NS, 25) + np.tile(np.arange(25) * clock.batch.P, 5)
    frames["due"][-1] = 9 * clock.NS
    frames["begin"] = frames["due"] + 100
    frames["posted"] = frames["begin"] + 200
    frames["local"] = frames["posted"] + 1800
    frames["size"][[24, 49, 124, 125]] = [16, 11, 20, 21]
    frames["written"] = frames["local"] + (frames["size"] > 0) * 501
    return frames, valid


def observe(data):
    frames, valid = data
    return clock.timeline(
        frames,
        np.array([2000, 10 * clock.NS]),
        11 * clock.NS,
        valid,
        9,
        {25: 16, 50: 11, 125: 20, -1: 21},
        False,
    )


def test_positive_ack_even_before_any_output():
    result = observe(fixture())
    assert result["silent"].tolist() == [2100] * 122
    assert result["burst"].tolist() == [2100] * 3
    assert result["turnaround"].tolist() == [1800] * 125
    assert result["send"].tolist() == [501] * 4


@pytest.mark.parametrize(
    "i,k,v",
    [
        (0, "posted", 0),
        (0, "local", 100),
        (0, "written", 2101),
        (24, "size", 0),
        (124, "size", 16),
        (125, "size", 0),
        (125, "local", 0),
        (2, "due", 3),
        (3, "begin", 0),
        (17, "posted", clock.NS),
        (12, "written", 0),
    ],
)
def test_missing_or_early_ack(i, k, v):
    data = fixture()
    data[0][i][k] = v
    with pytest.raises(ValueError):
        observe(data)


def test_probe_and_normal_modes_are_not_interchangeable():
    block = bytes([9, 1]) + b"example"
    end = bytes([8, 128]) + b"finish"
    normal = onboard.MAGIC + block + end
    wire = onboard.PROBE + b"\0" * 24 + block + b"\0" * 27 + end
    assert board.clean(wire, "probe", 52) == normal
    assert board.diagnostics(normal, {25: 9, -1: 8}, 52) == wire
    for bad in (wire + b"\0", wire[:-1], wire[:8] + wire[9:], wire[:-8] + b"\0", normal):
        with pytest.raises(ValueError):
            board.clean(bad, "probe", 52)
    with pytest.raises(ValueError):
        board.clean(wire, "normal", 52)


def test_do_not_count_unobserved_successors():
    score = dict.fromkeys(board.COUNTS, 0)
    board.check({**score, "events": 4, "starts": 3, "scored": 1, "common": 1})
    for wrong in (
        dict(scored=1),
        dict(parent=1),
        dict(peak=9),
        dict(active=1),
        dict(disabled=2),
        dict(chosen=1),
    ):
        with pytest.raises(ValueError):
            board.check({**score, **wrong})
