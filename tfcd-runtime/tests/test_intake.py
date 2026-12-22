import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from tfcd import intake
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.life_feed import Reader
from tfcd.motion_stream import MAX_LINE


def frames(start, n):
    for i in range(start, start + n):
        a = (7 if i % 2 else -7) if i % 200 < 100 else 0
        v = dict(at_ns=i * 40_000_000, torso=[a, 1, 9], arm=[0, a, 9], leg=[1, 2, a])
        yield json.dumps(v, separators=(",", ":")).encode() + b"\n"


def feed(store, data, sink):
    source = store.parent / (store.name + ".input")
    source.write_bytes(b"".join(data))
    with journal(store) as owner, source.open("rb") as f:
        intake.serve(Lab(owner, 200), f.fileno(), sink)


def make(tmp_path, name):
    store = tmp_path / name
    initialize(store)
    return store


def test_receipt_causality_and_exact_commits(tmp_path):
    old, new = (make(tmp_path, name) for name in ("old", "new"))
    for start, records in enumerate(
        [
            [*frames(0, 13), b'{"segment":true}\n', *frames(13, 31), *frames(51, 110)],
            [*frames(151, 23), b'{"segment":true}\n', *frames(174, 872)],
        ]
    ):
        expected = []
        with journal(old) as owner:
            reader = Reader(Lab(owner, 200))
            for i, raw in enumerate(records):
                x = reader.append(raw)
                if x is not None:
                    x.pop("confirmed")
                    expected.append(dict(kind="durable", line=i + 1, **x))
            pending = reader.window.n
            dropped = reader.dropped
        output = []
        feed(new, records, output.append)
        assert output[0]["kind"] == "start" and (output[0]["through"] < 0) == (start == 0)
        assert (
            output[-1]["kind"] == "end"
            and output[-1]["pending"] == pending
            and output[-1]["discarded"] == dropped
        )
        assert output[-1]["lines"] == len(records) and output[-1]["commits"] == len(expected)
        assert [d for d in output if d["kind"] == "durable"] == expected
        through = output[0]["through"]
        outstanding = []
        seen = 0
        for m in output[1:-1]:
            assert m["physical_authority"] is False
            if m["kind"] == "volatile":
                seen += 1
                if m["complete"]:
                    outstanding.append(m["line"])
                assert m["line"] == seen and "sha256" not in m and m["through"] == through
                assert m["queued"] == len(outstanding) <= intake.LIMIT
            else:
                assert outstanding.pop(0) == m["line"] and m["at_ns"] > through
                through = m["at_ns"]
        assert not outstanding and through == output[-1]["through"]
        assert (old / "state").read_bytes() == (new / "state").read_bytes()


def test_backpressure_and_fifo_after_write_stall(tmp_path, monkeypatch):
    store = make(tmp_path, "limited")
    release = Event()
    accepted = Event()
    before = intake.save
    committed = []

    def slow(lab, item):
        assert release.wait(8)
        committed.append(item.number)
        return before(lab, item)

    monkeypatch.setattr(intake, "save", slow)
    records = []

    def post(q):
        records.append(q)
        if q.get("queued") == intake.LIMIT:
            accepted.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(feed, store, frames(0, 300), post)
        try:
            assert accepted.wait(6)
            assert not committed and records[-1]["line"] == intake.LIMIT * 25
            assert all(d["through"] == -1 for d in records)
        finally:
            release.set()
        job.result(timeout=12)
    assert committed == list(range(25, 301, 25)) and records[-1]["peak"] == intake.LIMIT


def test_waiting_for_data_does_not_delay_completed_receipt(tmp_path):
    store = make(tmp_path, "stream")
    a, b = os.pipe()
    finished = Event()
    output = []

    def send(record):
        output.append(record)
        if record["kind"] == "durable":
            finished.set()

    try:
        with journal(store) as owner, ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(intake.serve, Lab(owner, 200), a, send)
            try:
                for row in frames(0, 25):
                    assert os.write(b, row) == len(row)
                assert finished.wait(4) and output[-1]["line"] == 25
            finally:
                os.close(b)
            job.result(timeout=5)
    finally:
        os.close(a)
    assert output[-1]["kind"] == "end"


def test_writer_exception_never_releases_later_commit(tmp_path, monkeypatch):
    store = make(tmp_path, "broken")
    original = intake.save

    def fail(lab, item):
        if item.number >= 50:
            raise OSError("injected disk fault")
        return original(lab, item)

    output = []
    with monkeypatch.context() as m:
        m.setattr(intake, "save", fail)
        with pytest.raises(OSError, match="injected"):
            feed(store, frames(0, 500), output.append)
    assert [d["line"] for d in output if d["kind"] == "durable"] == [25]
    assert not any(d["kind"] == "end" for d in output)
    rows = []
    feed(store, frames(25, 475), rows.append)
    assert rows[0]["through"] == 24 * 40_000_000 and rows[-1]["commits"] == 19
    ref = make(tmp_path, "control")
    feed(ref, frames(0, 500), lambda _: None)
    assert (store / "state").read_bytes() == (ref / "state").read_bytes()


@pytest.mark.parametrize(
    "raw",
    [b"not-json\n", b"{}", b'{"segment":1}', b'{"segment":true,"segment":true}', b" " * MAX_LINE + b"\n"],
)
def test_invalid_frame_gets_no_receipt(tmp_path, raw):
    store = make(tmp_path, "private")
    rows = []
    with pytest.raises(ValueError):
        feed(store, [raw], rows.append)
    assert len(rows) == 1 and rows[0]["kind"] == "start"


def test_cli_truncation_and_replay(tmp_path):
    store = tmp_path / "life"
    cmd = [sys.executable, "-m", "tfcd.intake", "--store", str(store)]

    def run(data, code):
        result = subprocess.run(cmd, input=data, capture_output=True, timeout=25)
        assert result.returncode == code, result.stderr
        return list(map(json.loads, result.stdout.splitlines()))

    first = run(b"".join(frames(0, 33)).rstrip(), 0)
    assert first[-1]["pending"] == 8 and first[-1]["commits"] == 1
    stale = run(b"".join(frames(24, 1)), 2)
    assert len(stale) == 1 and stale[0]["through"] == 24 * 40_000_000
    second = run(b"".join(frames(25, 25)), 0)
    assert second[-2]["revision"] == 2 and second[-1]["through"] == 49 * 40_000_000
