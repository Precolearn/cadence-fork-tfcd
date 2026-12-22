"""Distinguish host submission from an actual virtual-device response."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import serial_clock as clock
import serial_m4 as board


def fixture():
    valid = np.array([0, 1, 6])
    frames = np.zeros(76, dtype=clock.SPAN)
    frames["due"][:-1] = np.repeat(valid * clock.NS, 25) + np.tile(np.arange(25) * clock.batch.P, 3)
    frames["due"][-1] = 7 * clock.NS
    frames["begin"] = frames["due"] + 300
    frames["posted"] = frames["begin"] + 51
    frames["size"][[24, 49, 74, 75]] = [14, 6, 14, 19]
    mask = frames["size"] > 0
    frames["local"][mask] = frames["posted"][mask] + 200
    frames["written"][mask] = frames["posted"][mask] + 260
    return frames, valid


def observe(demo):
    frames, valid = demo
    return clock.timeline(
        frames, np.array([883, 8 * clock.NS]), 9 * clock.NS, valid, 7, board.START, 0, False
    )


def test_only_emitted_samples_have_guest_response_times():
    seen, metrics = observe(fixture())
    assert list(seen) == [24, 49, 74]
    assert list(metrics["uart"]) == [551, 551, 551]
    assert list(metrics["turnaround"]) == [200] * 3
    assert len(metrics["send"]) == 4
    assert list(metrics["post"]) == [351] * 75


@pytest.mark.parametrize(
    "i,k,v",
    [
        (0, "local", 351),
        (0, "written", 351),
        (24, "size", 6),
        (49, "size", 14),
        (74, "size", 0),
        (75, "posted", 0),
        (1, "due", 3),
        (74, "local", 0),
        (0, "begin", -1),
        (4, "posted", clock.NS),
    ],
)
def test_never_fill_in_a_missing_reply(i, k, v):
    data = fixture()
    data[0][i][k] = v
    with pytest.raises(ValueError):
        observe(data)


def test_diagnostics_are_distinct_from_actual_summary_records():
    trailer = board.DIAGNOSTIC.pack(b"TFCDARM1", 0, 318, 12, 152, 1012)
    assert board.diagnostic(trailer, 318)["stack"] == 1012
    with pytest.raises(ValueError):
        board.diagnostic(trailer, 28)
    with pytest.raises(ValueError):
        board.diagnostic(trailer, 318, 4)
    with pytest.raises(ValueError):
        board.diagnostic(b"TFCDARM2" + trailer[8:], 318)
    with pytest.raises(ValueError):
        board.diagnostic(board.DIAGNOSTIC.pack(b"TFCDARM1", 0, 318, 0, 152, 1012), 318)


def test_independent_fixture():
    expected, state, work = board.reference()
    assert len(expected) == 6179 and work["changes"] == 95 and state[1] == 1024
    assert expected.startswith(b"TFCDB001") and expected[-19:-17] == b"\xff\xff"
