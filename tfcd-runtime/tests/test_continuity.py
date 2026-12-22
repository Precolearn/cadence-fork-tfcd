import hashlib
import os
import struct
import subprocess

import numpy as np
import pytest

from tfcd.artifacts import BIN, DATA, fixture
from tfcd.continuity import Motor, Reserved
from tfcd.intervention import Tier
from tfcd.journal import MAX_PAIRS, MAX_PAYLOAD, initialize, journal
from tfcd.session import AuditSession


def step(a, x, t, last, replay=0, publish=True):
    stamp = t * 1000000 + 1
    c = a.observe(x, last, release_ns=stamp, entered_ns=stamp + 1, stamp_ns=stamp + 4)
    return c, a.update(replay=replay, publish=publish)


@pytest.mark.parametrize("cut", [2, 3, 65, 160, 412, 560])
def test_bit_exact_pending_replay(packed, signals, cut):
    live = AuditSession(packed)
    clone = None
    for t, x in enumerate(signals[: cut + 50]):
        if t == cut:
            payload = live.checkpoint()
            clone = AuditSession.restore(packed, payload)
            assert clone.checkpoint() == payload and live.last_action == clone.last_action
        args = (x, t, None if not t else t % 8 != 3, 3, t % 5 != 0)
        expected = step(live, *args)
        if clone:
            assert step(clone, *args) == expected
            assert clone.checkpoint() == live.checkpoint()
    assert clone is not None


def test_reject_malformed_structures(packed, signals):
    a = AuditSession(packed)
    step(a, signals[0], 0, None)
    a.observe(signals[1], True, release_ns=2000, entered_ns=2000, stamp_ns=2010)
    with pytest.raises(ValueError):
        a.checkpoint()
    a.update()
    data = a.checkpoint()
    for bad in [data[:-8], data[1:], data + b"\x00" * 8, bytes(len(data))]:
        with pytest.raises(ValueError):
            AuditSession.restore(packed, bad)
    other = packed.copy()
    other[0] += 0.0001
    with pytest.raises(ValueError):
        AuditSession.restore(other, data)
    for index, value in [(0, 0), (1, 1), (3, 0), (5, 2), (6, 9), (7, 8), (-1, 2**64 - 1)]:
        buf = bytearray(data[32:])
        struct.pack_into("<Q", buf, 32 + index * 8 if index >= 0 else -8, value)
        with pytest.raises(ValueError):
            AuditSession.restore(packed, hashlib.sha256(buf).digest() + buf)
    assert step(AuditSession.restore(packed, data), signals[2], 20, True)[0].local


def test_host_restart_and_rollback(tmp_path, packed, signals):
    path = tmp_path / "life"
    initialize(path)
    with journal(path) as j:
        with pytest.raises(BlockingIOError), journal(path):
            pass
        m = Motor(j, packed)
        m.step(0, signals[0], None)
        last = m.step(1, signals[1], True)
        r = m.commit()
        assert r.tick == 2 and m.peak_pending == 1
        assert j.reserve(10) == (0, 10)
    with pytest.raises(RuntimeError):
        j.reserve(1)
    with pytest.raises(ValueError), journal(path, floor=11):
        pass
    with journal(path, floor=10) as j:
        m = Motor(j, packed)
        assert m.session.last_action == last.action
        with pytest.raises(ValueError):
            m.step(1, signals[1], True)
        assert m.step(2, signals[2], False).version == 1
        gate = Reserved(j, 96)
        for _ in range(95):
            assert gate.observe(np.ones(24)).tier != Tier.MICRO
    p = path / "state"
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError), journal(path):
        pass
    p.unlink()
    with pytest.raises(FileNotFoundError), journal(path):
        pass
    with pytest.raises(FileExistsError):
        initialize(path)


def test_durable_limits_and_post_error(tmp_path):
    path = tmp_path / "life"
    initialize(path)
    with journal(path) as j:
        assert j.reserve(MAX_PAIRS) == (0, MAX_PAIRS)
        with pytest.raises(ValueError):
            j.reserve(1)
        with pytest.raises(ValueError):
            j.publish(1, b"0" * (MAX_PAYLOAD + 1))

    def fail(stage):
        if stage == "rename":
            raise OSError("injected crash")

    with journal(path) as j:
        with pytest.raises(OSError):
            j.publish(1, b"X", hook=fail)
        with pytest.raises(RuntimeError):
            j.publish(2, b"Y")
    with journal(path) as j:
        assert j.current.data == b"X" and j.current.reserved == MAX_PAIRS
        with pytest.raises(ValueError):
            j.publish(1, b"X")
        (path / "next").symlink_to(path / "state")
        j.publish(2, b"Y")
        assert not (path / "next").exists()
    os.chmod(path, 0o755)
    with pytest.raises(ValueError), journal(path):
        pass


def test_replay_drains_invisible_updates(tmp_path):
    # Previously 4097 consecutive non-publications overflowed *only* the verifier's ring.
    models, x, y = fixture()
    a = AuditSession(models[0])
    model = tmp_path / "model"
    model.write_bytes(models[0].tobytes())
    data = tmp_path / "data"
    data.write_bytes((DATA / "inputs.bin").read_bytes()[: 680 * 5 * 8])
    last = None
    with (tmp_path / "frames.bin").open("wb") as frames, (tmp_path / "lessons.bin").open("wb") as logs:
        for t in range(4760):
            c, u = step(a, x[0, t % 680], t, last, publish=False)
            stamp = t * 1000000 + 1
            last = bool(c.action == y[0, t % 680])
            frames.write(struct.pack("<5Q", stamp, stamp + 1, stamp + 5, 0, 0) + c.raw)
            if u:
                logs.write(bytes(48) + u)
    args = [BIN / "tfcd-replay", model, data, "1", "4760", "8000000", "1"]
    subprocess.run(args, check=True, cwd=tmp_path)
    with (tmp_path / "lessons.bin").open("r+b") as f:
        f.seek(48 + 24)
        f.write(bytes(8))
    assert subprocess.run(args, cwd=tmp_path).returncode == 2
