"""Immediate compact delivery, receipt identity, restart and explicit failure."""

import io
import json
import random
import subprocess
import sys
import zlib
from struct import pack

import pytest

from tfcd import brief, edge, imu
from tfcd.brief_receiver import Immediate
from tfcd.inlet import demo_data
from tfcd.intervals import Debounce
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.monitor import Receiver

START = edge.Position(-1, 0, Debounce())
T = 40_000_000


def raw(i, mask=0, cut=0, stamp=None):
    x = -1200 if i & 1 else 1200
    v = [n for flag in (1, 2, 4) for n in [x if flag & mask else 0, 0, 1200]]
    return imu.RECORD.pack(i * T if stamp is None else stamp, *v, cut)


def command(buf, start=START, *, good=True):
    p = subprocess.run(
        [brief.executable(), start.token()], input=imu.HEADER + buf, capture_output=True, timeout=5
    )
    assert (p.returncode == 0) == good
    return p.stdout


def records(buf, start=START):
    d = brief.Encoder(start)
    assert 0 < d.bytes <= 160
    return [x for i in range(0, len(buf), 28) if (x := d.next(buf[i : i + 28]))] + [d.next(None)]


def wire(packets):
    return brief.MAGIC + b"".join(packets)


def stream(home, data, *, packed=False, interval=12):
    if not home.exists():
        initialize(home)
    events = []
    with journal(home) as j:
        lab = Lab(j, 200)
        for a in ("chronicle", "timing"):
            lab.apply(dict(action=a, op="enable", sha256=j.current.digest))
        receiver = (
            Receiver(lab, "packed", 0, interval, events.append)
            if packed
            else Immediate(lab, 0, interval, events.append)
        )
        receiver.run(io.BytesIO(data))
        assert not lab.monitor["active"] and not lab.monitor["failed"]
        assert lab.monitor["uncommitted"] == 0
        with pytest.raises(RuntimeError):
            receiver.run(io.BytesIO(data))
        return events, j.current, edge.position(lab)


def test_every_second_before_the_next_frame(tmp_path):
    source = demo_data()
    rows = records(source)
    assert [len(r) for r in rows] == [14] + 1023 * [6] + [19]
    data = wire(rows)
    assert data == command(source) and len(data) == 6179
    received = stream(tmp_path / "brief", data)
    assert received == stream(tmp_path / "packed", imu.HEADER + source, packed=True)
    events = received[0]
    assert sum(e.get("confirmed") is not None for e in events) == 95
    assert len([e for e in events if "second" in e]) == 1024
    assert any(e["kind"] == "seen" and e["saved"] < e["second"] for e in events)
    assert events[-1]["frames"] == 25 * 1024
    assert events[-1]["through"] == 1024 * 10**9 - T


def test_immediate_vs_durable_and_clean_tail(tmp_path):
    data = b"".join(raw(i) for i in range(25 * 5 + 6))
    blocks = records(data)
    for interval in [1, 12, 60]:
        a = stream(tmp_path / f"b{interval}", wire(blocks), interval=interval)
        b = stream(tmp_path / f"p{interval}", imu.HEADER + data, packed=True, interval=interval)
        assert a == b
        assert a[0][-1]["incomplete"] == 6
        assert a[0][-1]["commits"] == (5 if interval == 1 else 3)
    for n in [0, 1, 24]:
        part = data[: 28 * n]
        s = stream(tmp_path / f"tail{n}", command(part))
        assert s[0][-1]["incomplete"] == n and s[2] == START


def test_times_counts_and_bytewise_reader():
    # 2 partial readings before a cut, 25 after, a one-ns jitter at
    # the next second, a forced segment on the regular grid, then EOF.
    parts = [raw(i, 3, cut=int(i in (2, 52)), stamp=i * T + (i >= 51)) for i in range(80)]
    blocks = records(b"".join(parts))
    assert list(map(len, blocks)) == [26, 14, 14, 19]

    class Slow(io.BytesIO):
        def read(self, n):
            return super().read(min(1, n))

    r = brief.Reader(Slow(wire(blocks)), START)
    a, b, c, tail = [r.receive() for _ in blocks]
    assert a.rows[0].number == 27 and a.discarded == 2 and a.cause == edge.FIRST
    assert b.rows[0].at_ns == T * 51 + 1 and b.cause == edge.CHANGE and b.cursor.pulse.stable == 3
    assert c.cursor.pulse == Debounce(None, 3) and c.cause == edge.FIRST
    assert tail.cause == edge.END and tail.pending == 3 and r.done
    with pytest.raises(RuntimeError):
        r.receive()


@pytest.mark.parametrize("seed", [0, 1, 2, 7, 8, 12])
def test_jitter_and_fragmentation_with_restart(tmp_path, seed):
    g = random.Random(seed)
    stamp = 0
    chunks = []
    for i in range(1491):
        stamp += (
            g.choice((32_000_000, 48_000_000, T, g.randint(32_000_000, 48_000_000)))
            if i % 101
            else g.choice((1, 31_999_999, 48_000_001, 62_000_000_000))
        )
        chunks.append(raw(i, (i // 22) % 8, int(i % 143 == 0), stamp))
    before = START
    for start, stop in ((0, 688), (688, 1491)):
        src = b"".join(chunks[start:stop])
        sent = command(src, before)
        assert sent == wire(records(src, before))
        lhs = stream(tmp_path / "small", sent)
        rhs = stream(tmp_path / "large", imu.HEADER + src, packed=True)
        assert lhs == rhs
        before = lhs[2]


def read_all(data, at=START):
    r = brief.Reader(io.BytesIO(data), at)
    while not r.done:
        r.receive()


def test_integrity_order_and_size():
    blocks = records(b"".join(raw(i, cut=int(i == 1)) for i in range(90)))
    observed = wire(blocks)
    read_all(observed)
    for n in range(len(observed)):
        with pytest.raises(ValueError):
            read_all(observed[:n])
        for bit in range(8):
            altered = bytearray(observed)
            altered[n] ^= 1 << bit
            with pytest.raises(ValueError):
                read_all(bytes(altered))
    a, b, c, tail = blocks
    for broken in (
        [a, a, b, c, tail],
        [a, c, b, tail],
        [a, c, tail],
        [b, c, tail],
        [a, b, c, tail, tail],
    ):
        with pytest.raises(ValueError):
            read_all(wire(broken))
    with pytest.raises(ValueError):
        read_all(observed, edge.Position(960_000_000, 1, Debounce(None, 0)))


def test_inconsistent_observations_with_valid_checksum():
    stamp = 960_000_000
    for body in [
        pack("<Hq", 0x8000 + 75 * 128 + 8 + 16, stamp),  # confirmation and cut
        pack("<Hq", 0x8000 + 75 * 128 + 8, 5),  # too early
        pack("<Hq", 0x8000 + 76 * 128 + 8, stamp),
        pack("<Hq", 0x8000 + 75 * 128 + 8 + 32, stamp),
        pack("<HqIII", 0xC008, stamp, 0, 75, 0),
        pack("<HqIII", 0xC028, stamp, 1, 75, 0),
        pack("<HBIII", 65535, 25, 0, 75, 0),
        pack("<HBIII", 65535, 0, 8, 24, 0),
    ]:
        rawdata = body + pack("<I", zlib.crc32(brief.prefix(START) + body))
        with pytest.raises(ValueError):
            brief.decode(rawdata, START, 0)


def test_lost_pending_resumes_at_the_persisted_position(tmp_path):
    home = tmp_path / "resume"
    initialize(home)
    frames = b"".join(raw(i) for i in range(25 * 26))
    blocks = records(frames)
    events = []
    with journal(home) as j:
        lab = Lab(j, 200)
        for a in ("chronicle", "timing"):
            lab.apply(dict(action=a, op="enable", sha256=j.current.digest))
        reader = Immediate(lab, 0, 12, events.append)
        with pytest.raises(ValueError):
            reader.run(io.BytesIO(wire(blocks[:11])))
        saved = edge.position(lab)
        assert lab.monitor["failed"] and not lab.monitor["active"]
        assert saved.saved == 2 and events[-1]["second"] == 11 and events[-1]["uncommitted"] == 9
        prior = j.current
    with journal(home) as j:
        assert j.current == prior
        lab = Lab(j, 200)
        with pytest.raises(ValueError):
            Immediate(lab, 0, 12, events.append).run(io.BytesIO(wire(blocks[11:])))
        assert prior == j.current
    rest = command(frames[2 * 700 :], saved)
    assert rest == wire(blocks[2:])
    new = stream(home, rest)
    baseline = stream(tmp_path / "normal", imu.HEADER + frames, packed=True)
    assert new[1:] == baseline[1:]


def test_sensor_errors_are_atomic():
    f = [raw(i) for i in range(28)]
    d = brief.Encoder(START)
    for v in f[:24]:
        assert not d.next(v)
    for invalid in (b"", f[23], f[24][1:], f[24] + b"\0", f[24][:-1] + b"\x7f", f[24][:-3] + b"\x7f\0\0"):
        with pytest.raises(ValueError):
            d.next(invalid)
    assert d.next(f[24]) == records(b"".join(f[:25]))[0]
    assert len(d.next(None)) == 19
    for after in (None, f[25]):
        with pytest.raises(ValueError):
            d.next(after)
    for bad in [
        edge.Position(-1, 1, Debounce()),
        edge.Position(0, 0, Debounce()),
        edge.Position(2**63, 1, Debounce(None, 1)),
        edge.Position(10**9, 1, Debounce(None, 256)),
    ]:
        with pytest.raises(ValueError):
            brief.Encoder(bad)
    assert command(f[0] + f[0], good=False) == brief.MAGIC
    assert command(f[0] + b"x", good=False) == brief.MAGIC


def test_public_cli_and_boundaries(tmp_path):
    root = tmp_path / "store"
    args = [sys.executable, "-m", "tfcd.brief_cli"]

    def call(*cmd, data=b"", ok=True):
        p = subprocess.run([*args, *cmd], input=data, capture_output=True, timeout=15)
        assert (p.returncode == 0) == ok, p.stderr
        return p.stdout

    call("status", "--store", root, ok=False)
    call("receive", "--interval", "61", "--store", root, ok=False)
    assert not root.exists()
    data = demo_data()[: 6 * 700]
    one = call("send", data=imu.HEADER + data[: 4 * 700])
    assert one == command(data[: 4 * 700])
    reply = call("receive", "--store", root, "--timing", "--retain", data=one)
    assert json.loads(reply.splitlines()[-1])["saved"] == 4
    p = call("status", "--store", root).decode().strip()
    assert p.startswith("3960000000:4:")
    second = call("send", "--resume", p, data=imu.HEADER + data[4 * 700 :])
    saved = json.loads(call("receive", "--store", root, data=second).splitlines()[-1])
    assert saved["saved"] == 6 and saved["physical_authority"] is False
    call("send", "--resume", "2:1:3:4", data=imu.HEADER, ok=False)
    call("receive", "--store", root, data=one, ok=False)
    assert call("status", "--store", root).startswith(b"5960000000:6:")


def test_progress_reaches_client_without_waiting_for_another_second(tmp_path):
    root = tmp_path / "stream"
    initialize(root)
    data = records(b"".join(raw(i) for i in range(25 * 16)))
    log = []

    class ObservingReader(io.BytesIO):
        def read(self, n):
            pos = self.tell()
            if pos in offsets:
                seen = sum("second" in item for item in log)
                assert seen == offsets[pos]
            return super().read(n)

    offsets = {len(wire(data[:i])): i for i in range(len(data))}
    with journal(root) as j:
        lab = Lab(j, 200)
        Immediate(lab, 0, 12, log.append).run(ObservingReader(wire(data)))
        assert lab.monitor["format"] == "brief" and lab.monitor["observed"] == 16
        assert [i["second"] for i in log if i["kind"] == "durable" and "second" in i] == [1, 2, 14]
        assert log[-2]["reason"] == "eof" and log[-1]["saved"] == 16
