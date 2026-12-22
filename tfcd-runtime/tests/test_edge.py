"""Whole-batch validation, byte equivalence and resumption on the saved position."""

from __future__ import annotations

import io
import itertools
import json
import random
import subprocess
import sys
import zlib

import pytest

from tfcd import edge, imu
from tfcd.inlet import demo_data
from tfcd.intervals import Debounce
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.monitor import Receiver


def convert(raw, seed=None):
    args = [edge.executable()]
    if seed is not None:
        args.append(seed)
    return subprocess.run(
        args, input=imu.HEADER + raw, capture_output=True, timeout=15, check=True
    ).stdout


def packets(wire, start=None):
    if start is None:
        start = edge.Position(-1, 0, Debounce())
    r = edge.Reader(io.BytesIO(wire), start)
    while not r.done:
        yield r.receive()
    with pytest.raises(RuntimeError):
        r.receive()


def stream(home, mode, wire):
    events = []
    if not home.exists():
        initialize(home)
    with journal(home) as j:
        lab = Lab(j, 200)
        for action in ("chronicle", "timing"):
            lab.apply(dict(action=action, op="enable", sha256=j.current.digest))
        receiver = Receiver(lab, mode, 0, 12, events.append)
        receiver.run(io.BytesIO(wire))
        assert not lab.monitor["active"] and not lab.monitor["failed"]
        return events, j.current, edge.position(lab)


def messy(seed, n):
    g = random.Random(seed)
    stamp = 0
    for i in range(n):
        if i:
            stamp += (
                g.choice([32000000, 48000000, 40000000, g.randrange(32000000, 48000001)])
                if i % 137
                else g.choice([1, 31999999, 48000001, 2_000_000_000])
            )
        axes = [
            g.choice([0, 0, 0, -12, 12, -19968, 19968]) if j % 3 == 0 and i // 400 % 3 else 4
            for j in range(9)
        ]
        yield imu.RECORD.pack(stamp, *axes, int(i % 211 in (73, 74, 75)))


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        demo_data()[:28],
        demo_data()[:700],
        demo_data()[: 28 * 43],
        b"".join(messy(12, 14501)),
        b"".join(messy(99, 3000)),
    ],
    ids=["empty", "one", "complete", "tail", "jitter", "cuts"],
)
def test_equivalent_raw_and_batched_including_incomplete(tmp_path, raw):
    wire = convert(raw)
    left = stream(tmp_path / "original", "packed", imu.HEADER + raw)
    right = stream(tmp_path / "edge", "edge", wire)
    assert left == right
    items = list(packets(wire))
    assert (
        items[-1].cursor == left[-1] and items[-1].cause == edge.END and items[-1].frames * 28 == len(raw)
    )
    assert all(p.size <= 196 for p in items)
    assert sum(p.size for p in items) + 8 == len(wire)
    assert all(p.rows and p.rows[-1].at_ns == p.cursor.through for p in items[:-1])


def test_exact_triggers_source_and_terminal(tmp_path):
    raw = demo_data()
    wire = convert(raw)
    batches = list(packets(wire))
    assert {p.cause for p in batches} == {1, 2, 3, 4}
    assert max(len(p.rows) for p in batches) == 12
    assert sum(len(p.rows) for p in batches) == 1024
    assert sum(p.cause == 2 for p in batches) == 95
    assert batches[-1].cursor.through == 1024_000_000_000 - 40_000_000
    samples = list(itertools.chain.from_iterable(p.rows for p in batches))
    assert [p.number for p in samples] == [25 * i for i in range(1, 1025)]
    assert len(wire) < len(raw) // 20
    test = subprocess.run(
        [sys.executable, "-m", "tfcd.edge"],
        input=imu.HEADER + raw,
        timeout=15,
        capture_output=True,
        check=True,
    )
    assert test.stdout == wire and not test.stderr


def test_whole_batch_or_none_after_damage(tmp_path):
    raw = demo_data()[: 700 * 50]
    wire = convert(raw)
    entries = list(packets(wire))
    after = 8 + entries[0].size
    size = entries[1].size
    follow = after + size
    first = wire[8:after]
    second = wire[after:follow]

    def run(i, broken):
        p = tmp_path / str(i)
        initialize(p)
        with journal(p) as j:
            lab = Lab(j, 200)
            receiver = Receiver(lab, "edge", 0, 12, lambda _: None)
            with pytest.raises(ValueError):
                receiver.run(io.BytesIO(broken))
            assert lab.monitor["failed"] and lab.monitor["observed"] == 1
            assert edge.position(lab) == entries[0].cursor

    run("duplicate", wire[:after] + first + wire[after:])
    run("lost", wire[:after] + wire[follow:])
    run("truncated", wire[: follow - 1])
    run("no-end", wire[:after])
    p = bytearray(second)
    p[-1] ^= 1
    run("checksum", wire[:after] + p + wire[follow:])
    for j, offset in enumerate([0, 1, 2, 3, 4, 12, 20, 24, 25, 26, 27, edge.HEADER.size + 12]):
        edit = bytearray(second[:-4])
        edit[offset] ^= 128
        change = edit + edge.CHECK.pack(zlib.crc32(edit))
        run("wrong" + str(j), wire[:after] + change + wire[follow:])
    with pytest.raises(ValueError):
        list(packets(wire + b"x"))
    for index in [0, 3, 7, 8, len(wire) - 1]:
        with pytest.raises(ValueError):
            list(packets(wire[:index]))


def test_independent_verification_of_all_reported_boundaries():
    wire = convert(demo_data()[: 700 * 46])
    entries = list(packets(wire))
    offset = 8
    start = edge.Position(-1, 0, Debounce())
    count = 0
    for p in entries:
        head = bytearray(wire[offset : offset + p.size - 4])
        for i, _r in enumerate(p.rows):
            k = edge.HEADER.size + i * edge.ROW.size
            for z in (k, k + 12):
                edit = head.copy()
                if z == k:
                    edit[k : k + 8] = bytes(8)
                else:
                    edit[k + 12] ^= 32
                with pytest.raises(ValueError):
                    edge.decode(edit + edge.CHECK.pack(zlib.crc32(edit)), start, count)
        offset += p.size
        start = p.cursor
        count = p.frames


def test_resume_after_transport_interruption_by_the_saved_anchor(tmp_path):
    path = tmp_path / "state"
    raw = demo_data()[: 700 * 108]
    wire = convert(raw)
    batch = list(packets(wire))
    prefix = next(i for i, p in enumerate(batch) if p.cause == 3)
    offset = 8 + sum(p.size for p in batch[: prefix + 1])

    def invoke(data):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "tfcd.lab",
                "--store",
                str(path),
                "--pipe",
                "edge",
                "--timing",
                "--retain",
            ],
            input=data,
            capture_output=True,
            timeout=15,
        )

    failed = invoke(wire[: offset + 11])
    assert failed.returncode == 2
    expected = batch[prefix].cursor
    output = json.loads(failed.stdout.splitlines()[-1])
    assert output["kind"] == "durable" and output["through"] == expected.through
    anchor = subprocess.check_output(
        [sys.executable, "-m", "tfcd.edge", "--state", str(path)], timeout=10, text=True
    ).strip()
    assert anchor == expected.token()
    snap = (path / "state").read_bytes()
    assert invoke(wire).returncode == 2 and (path / "state").read_bytes() == snap
    future = raw[expected.saved * 700 :]
    supplement = subprocess.check_output(
        [sys.executable, "-m", "tfcd.edge", "--resume=" + anchor], input=imu.HEADER + future, timeout=15
    )
    assert supplement == edge.MAGIC + wire[offset:]
    success = invoke(supplement)
    assert success.returncode == 0 and json.loads(success.stdout.splitlines()[-1])["saved"] == 108
    _, record, _ = stream(tmp_path / "fresh", "packed", imu.HEADER + raw)
    assert record.encode() == (path / "state").read_bytes()


def test_invalid_raw_source_or_position_refuses_completion(tmp_path):
    cli = edge.executable()
    for body in [
        b"",
        imu.HEADER + b"x",
        imu.HEADER + demo_data()[:700] * 2,
        imu.HEADER + imu.RECORD.pack(0, 20001, *([0] * 9)),
        imu.HEADER + imu.RECORD.pack(0, *([0] * 9), 2),
    ]:
        p = subprocess.run([cli], input=body, capture_output=True, timeout=5)
        assert p.returncode == 2
        with pytest.raises(ValueError):
            list(packets(p.stdout))
    for token in (
        "",
        "1:0:255:255",
        "-1:1:0:0",
        "1::",
        "1:2:3:9",
        "1000000000:2:1:8",
        "1" * 3000 + ":1:0:0",
        "-1:0:255:255:0",
    ):
        assert (
            subprocess.run([cli, token], input=imu.HEADER, capture_output=True, timeout=5).returncode == 2
        )
    root = tmp_path / "unused"
    command = [
        sys.executable,
        "-m",
        "tfcd.lab",
        "--pipe",
        "edge",
        "--interval",
        "1",
        "--store",
        str(root),
    ]
    p = subprocess.run(command, input=convert(b""), capture_output=True, timeout=10)
    assert p.returncode == 2 and not root.exists()


def test_unreachable_work_totals_are_rejected_even_with_fresh_checksum():
    cold = b"".join(imu.RECORD.pack(i * 40_000_000, *([0] * 9), 0) for i in range(25))
    wire = convert(cold)
    packet = next(packets(wire))
    start = edge.Position(-1, 0, Debounce())
    assert packet.additions == 75 and packet.early == 0
    for work, hits in [(74, 1), (75, 1), (75, 2), (76, 0), (74, 0)]:
        body = bytearray(wire[8 : 8 + packet.size - 4])
        body[28:36] = work.to_bytes(4, "little") + hits.to_bytes(4, "little")
        with pytest.raises(ValueError, match="work counts"):
            edge.decode(body + edge.CHECK.pack(zlib.crc32(body)), start, 0)


def test_fragment_bounds_include_many_short_or_full_discarded_windows(tmp_path):
    stamp = 0
    frames = []
    for n in (25, 2, 1, 23, 24, 24, 1, 24, 14, 25, 25, 1, 1, 24, 23, 2, 22, 24):
        for i in range(n):
            frames.append(imu.RECORD.pack(stamp, *([19968 * (-1) ** i] * 9), int(i == 0)))
            stamp += 32_000_000
    raw = b"".join(frames)
    assert stream(tmp_path / "packed", "packed", imu.HEADER + raw) == stream(
        tmp_path / "edge", "edge", convert(raw)
    )
    assert list(packets(convert(raw)))[-1].pending == 24
