"""The installed sensor sender and ordinary host share an exact saved cursor."""

import json
import subprocess
import sys

import pytest

from tfcd import imu, onboard, onboard_sender
from tfcd.inlet import demo_data

SEND = [sys.executable, "-m", "tfcd.onboard_sender"]
DECODE = [sys.executable, "-m", "tfcd.onboard"]
PLAIN = [sys.executable, "-m", "tfcd.brief_cli"]


def invoke(cmd, data):
    return subprocess.check_output(cmd, input=data, timeout=20)


def test_saved_progress_and_acknowledged_forecasts(tmp_path):
    s = demo_data()
    raw = imu.HEADER + s[: 700 * 96]
    out = invoke(SEND, raw)
    log = tmp_path / "forecasts.jsonl"
    brief = invoke([*DECODE, "--forecasts", log], out)
    assert invoke([*PLAIN, "send"], raw) == brief
    messages = [json.loads(line) for line in log.read_bytes().splitlines()]
    assert messages and messages[0]["first"]
    assert all(row["choice"] != row["mask"] for row in messages)
    assert (
        subprocess.run(
            [*DECODE, "--forecasts", log], input=out, capture_output=True, timeout=10
        ).returncode
        == 2
    )
    assert [json.loads(line) for line in log.read_bytes().splitlines()] == messages
    path = tmp_path / "saved"
    actual = invoke([*PLAIN, "receive", "--store", path], brief)
    assert json.loads(actual.splitlines()[-1])["saved"] == 96
    saved = invoke([*PLAIN, "status", "--store", path], b"").decode().strip()
    later = imu.HEADER + s[700 * 96 : 700 * 153]
    packet = invoke([*SEND, "--resume", saved], later)
    assert invoke([*DECODE, "--position", saved], packet) == invoke(
        [*PLAIN, "send", "--resume", saved], later
    )
    assert subprocess.run(DECODE, input=packet, capture_output=True, timeout=10).returncode == 2
    assert not subprocess.run(
        [*SEND, "--resume", "1:1:1:1"], input=raw, capture_output=True, timeout=10
    ).stdout
    assert onboard.position(saved).saved == 96


def test_reject_modified_executable(tmp_path, monkeypatch):
    binary = onboard_sender.executable()
    (tmp_path / binary.name).write_bytes(binary.read_bytes()[:-1])
    tag = "onboard.sha256"
    (tmp_path / tag).write_bytes((binary.parent / tag).read_bytes())
    monkeypatch.setattr(onboard_sender, "BIN", tmp_path)
    with pytest.raises(ValueError, match="executable"):
        onboard_sender.executable()
