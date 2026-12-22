import json
import os
import subprocess
import sys
from threading import Event

import pytest

from tfcd.ingest import CAPACITY, Ingress, queued_lines


def test_orderly_close_and_separate_owner():
    done = []
    lane = Ingress(lambda x: done.append((x.index, x.payload)))
    with lane.running():
        for i in range(CAPACITY):
            assert lane.post(bytes([i])).index == i
    assert done == list(enumerate(bytes([j]) for j in range(CAPACITY)))
    assert lane.peak <= CAPACITY and lane.completed == lane.accepted
    assert not lane.worker.is_alive()
    with pytest.raises(RuntimeError):
        lane.post(b"read")


def test_stop_when_full_never_publishes_the_tail():
    began = Event()
    finish = Event()
    seen = []

    def consume(packet):
        began.set()
        assert finish.wait(5)
        seen.append(packet.index)

    lane = Ingress(consume)
    with pytest.raises(RuntimeError, match="queue full"), lane.running():
        lane.post(b"first")
        assert began.wait(5)
        try:
            for _ in range(CAPACITY + 1):
                lane.post(b"next")
        finally:
            finish.set()
    assert lane.peak == CAPACITY and lane.completed == 1 and seen == [0]
    assert not lane.items and not lane.worker.is_alive()


def test_stale_or_mutable_input_terminates(monkeypatch):
    seen = []
    for data in (b"", bytearray(b"edit"), b" " * 4097):
        with pytest.raises(ValueError), Ingress(seen.append).running() as lane:
            lane.post(data)
    monkeypatch.setattr("tfcd.ingest.MAX_WAIT_NS", -1)
    with pytest.raises(RuntimeError, match="stale"), Ingress(seen.append).running() as lane:
        lane.post(b"late")
    assert not seen


def test_complete_and_partial_lines_and_fault_with_open_pipe():
    seen = []
    a, b = os.pipe()
    try:
        os.write(b, b"1\n22\n3")
        os.close(b)
        queued_lines(a, 3, seen.append)
    finally:
        os.close(a)
    assert seen == [b"1\n", b"22\n", b"3"]

    def fail(x):
        raise OSError("storage fault")

    a, b = os.pipe()
    try:
        os.write(b, b"ok\npart")
        with pytest.raises(RuntimeError, match="storage fault"):
            queued_lines(a, 100, fail)
    finally:
        os.close(a)
        os.close(b)


def test_overlong_line():
    a, b = os.pipe()
    try:
        os.write(b, b"12345678")
        os.close(b)
        with pytest.raises(ValueError):
            queued_lines(a, 3, lambda _: None)
    finally:
        os.close(a)


@pytest.mark.parametrize(
    "name,options,prompt",
    [("live", ["--learn"], "記得什麼"), ("field_stream", ["--store"], "學會哪些詞")],
)
def test_paced_cli_reader_accepts_split_json_then_eof(tmp_path, name, options, prompt):
    with subprocess.Popen(
        [sys.executable, "-m", "tfcd." + name, "--queued", *options, str(tmp_path / "stream")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as p:
        line = json.dumps({"ask": prompt}, ensure_ascii=False).encode()
        p.stdin.write(line[:-4])
        p.stdin.flush()
        output, error = p.communicate(line[-4:] + b"\n" + line, timeout=15)
        assert p.returncode == 0, error.decode()
        a, b = map(json.loads, output.splitlines())
        assert a == b and not a["physical_authority"]
