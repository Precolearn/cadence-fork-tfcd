from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tfcd.cli import MAX_FRAME, self_test, serve, unix
from tfcd.runtime import Settings, stream
from tfcd.safety import Disposition, Guard, Limits

CONFIG = Path(__file__).parents[1] / "config/default.toml"


def settings(**changes):
    args = dict(rate_hz=50, torque_nm=2.0, speed_rad_s=3.0, damping=0.5)
    args.update(changes)
    return Limits(**args)


def command(guard, t, **changes):
    args = dict(source_ns=t, heartbeat_ns=t, emergency=False, manual=False, curiosity=False)
    args.update(changes)
    return guard.evaluate(t, **args)


def test_default_has_no_plant_authority():
    assert Settings.load(CONFIG) == Settings()
    assert self_test()["physical_authority"] is False
    assert command(Guard(), 1).state == Disposition.OFF
    assert Guard().evaluate(1, source_ns=1, heartbeat_ns=1).state == Disposition.TRIPPED
    assert command(Guard(settings()), 2, curiosity=True).state == Disposition.OFF


@given(st.floats(allow_infinity=False, allow_nan=False), st.floats(allow_infinity=False, allow_nan=False))
def test_shadow_saturation_and_rate(torque, speed):
    g = Guard(settings())
    result = command(g, 0, torque=torque, speed=speed)
    assert result.state == Disposition.REVIEW
    assert abs(result.speed_rad_s) <= 3 and abs(result.torque_nm) <= 2
    assert not result.physical_authority
    assert command(g, 19_999_999).state == Disposition.RATE_LIMIT
    assert command(g, 20_000_000).state == Disposition.REVIEW


def test_shadow_damping_only_with_valid_measurement():
    g = Guard(settings())
    stale = command(g, 8_000_001, source_ns=0, measured_speed=1.2, torque=4, speed=99)
    assert (
        stale.state == Disposition.DAMP
        and stale.torque_nm == pytest.approx(-0.6)
        and stale.speed_rad_s == 0
    )
    assert command(g, 8_000_002, source_ns=None, measured_speed=3.001).state == Disposition.TRIPPED
    assert command(g, 99_000_000).state == Disposition.TRIPPED
    assert command(Guard(settings()), 9_000_000, source_ns=1_000_000).state == Disposition.REVIEW


@pytest.mark.parametrize(
    "changes",
    [
        {"emergency": True},
        {"manual": True},
        {"heartbeat_ns": None},
        {"heartbeat_ns": 0},
        {"source_ns": 10**10},
        {"measured_speed": float("nan")},
        {"torque": float("inf")},
        {"emergency": 0},
    ],
)
def test_trips_retire_active_stream(changes):
    g = Guard(settings())
    command(g, 0)
    answer = command(g, 21_000_000, **changes)
    assert answer.state in (Disposition.TRIPPED, Disposition.TAKEOVER)
    assert command(g, 50_000_000).state == Disposition.TRIPPED
    assert not answer.physical_authority and answer.speed_rad_s == answer.torque_nm == 0


@pytest.mark.parametrize(
    "config",
    [
        "enable_actuator = true",
        "tau_us=0",
        "seed=220",
        'mode="isa"',
        "[shadow]\narm=true",
        "[shadow]\nrate_hz=true",
        "[shadow]\ndamping=nan",
        'mode="ros2"',
    ],
)
def test_policy_rejects_unknown_authority(tmp_path, config):
    p = tmp_path / "c.toml"
    p.write_text(config)
    with pytest.raises(ValueError):
        Settings.load(p)


def test_bad_frames_are_never_reused():
    ok = b'{"g":[0,0,1],"stamp_ns":1}\n'
    for message in (
        b"{",
        b"[]\n",
        b'{"g":[0,0,0],"stamp_ns":NaN}\n',
        b"\xff\n",
        b'{"g":[0,0,1],"stamp_ns":1,"stamp_ns":2}\n',
        ok[:-1],
        b" " * MAX_FRAME + b"{}\n",
    ):
        out = io.BytesIO()
        assert serve(io.BytesIO(message), out, Settings(mode="imu")) == 2
        assert json.loads(out.getvalue())["retired"]
    out = io.BytesIO()
    assert serve(io.BytesIO(ok + ok + ok), out, Settings(mode="imu")) == 2
    assert len(out.getvalue().splitlines()) == 2
    engine = stream(Settings(mode="motion"))
    with pytest.raises(ValueError):
        engine({"position": []})
    with pytest.raises(RuntimeError):
        engine({})


def test_unix_once_and_permissions(tmp_path):
    os.chmod(tmp_path, 0o700)
    path = tmp_path / "s"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(CONFIG.parents[1] / "src")
    with subprocess.Popen(
        [sys.executable, "-m", "tfcd.cli", "--socket", str(path), "--once", "--mode", "imu"], env=env
    ) as proc:
        try:
            deadline = time.monotonic() + 15
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
                c.settimeout(3)
                while True:
                    try:
                        c.connect(str(path))
                        break
                    except (FileNotFoundError, ConnectionRefusedError):
                        if time.monotonic() >= deadline or proc.poll() is not None:
                            raise
                        time.sleep(0.01)
                assert path.stat().st_mode & 0o777 == 0o600
                c.sendall(b'{"g":[0,0,1],"stamp_ns":1}\n')
                c.shutdown(socket.SHUT_WR)
                result = json.loads(c.makefile("rb").readline())
                assert result["mode"] == "imu" and not result["physical_authority"]
            assert proc.wait(timeout=5) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
    assert not path.exists()
    path.write_text("do not overwrite")
    with pytest.raises(OSError):
        unix(path, Settings(), once=True)
    assert path.read_text() == "do not overwrite"
    tmp_path.chmod(0o755)
    with pytest.raises(ValueError):
        unix(path, Settings(), once=True)
