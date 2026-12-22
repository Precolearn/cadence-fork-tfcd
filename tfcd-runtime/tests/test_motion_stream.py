import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from tfcd.journal import journal
from tfcd.motion_data import foundation
from tfcd.motion_stream import Classroom, Stream, calibration, decode, demo, packed, start, unpack
from tfcd.scout import Reader, Teacher


def frame(i, axis=0):
    v = [0.0] * 3
    v[axis] = 9.8 + (i * 7 % 23 - 12) / 5
    return dict(at_ns=i * 40000000, torso=v, arm=v, leg=v)


def raw(data):
    return (json.dumps(data) + "\n").encode()


def read(s, n=500, offset=0):
    return [r for i in range(offset, offset + n) if (r := s.accept(frame(i)))]


def data():
    for j, name in enumerate(("站立", "坐姿", "躺臥", "步行")):
        yield raw(dict(reference=name))
        for i in range(75):
            yield raw(frame(i, j % 3))


def test_references():
    values = list(data())
    personal = calibration(values)
    assert personal.landmarks != foundation().landmarks
    assert personal.donors == foundation().donors
    assert unpack(packed(Reader.build(personal))) == Reader.build(personal)
    for v in [
        values[:-1],
        [*values, b"{}"],
        values[1:],
        values[:2] + values[3:],
        values[:77] + values[1:76] + values[152:],
    ]:
        with pytest.raises(ValueError):
            calibration(v)
    for invalid in [b"[]", b'{"a":1,"a":2}', b" { }" * 1000, b"invalid"]:
        with pytest.raises(ValueError):
            decode(invalid)
    with pytest.raises(ValueError):
        unpack(b"{}")
    assert demo() == demo()


def test_expiry_gap_and_restart(tmp_path):
    folder = tmp_path / "stream"
    start(folder, Reader.build(Teacher()))
    with pytest.raises(FileExistsError):
        start(folder, Reader.build(Teacher()))
    with journal(folder) as w:
        flow = Stream(w)
        first = read(flow)
        assert len(first) == 20 and not any(x["guess"] or x["physical_authority"] for x in first)
        q = first[-1]["question"]
        assert q["from_ns"] == q["slot"] * 10**9
        newest = read(flow, 500, 500)[-1]["question"]
        with pytest.raises(ValueError):
            flow.accept(dict(reply=q["id"], word="舊"))
        outcome = flow.accept(dict(reply=newest["id"], word="鼓"))
        assert outcome["replayed"] == "鼓" and outcome["prior"] is None
        with pytest.raises(ValueError):
            flow.accept(dict(reply=newest["id"], word="鼓"))
        assert len(flow.reader.lessons) == 1
        pending = read(flow, 500, 1000)[-1]["question"]["id"]
        assert flow.accept(frame(1501))["event"] == "gap"
        with pytest.raises(ValueError):
            flow.accept(dict(reply=pending, word="鼓"))
        assert read(flow, 24, 1502)[0]["from_ns"] == 1501 * 40000000
        assert len(flow.batch) == 1
        with pytest.raises(ValueError):
            flow.accept(dict(**frame(1526), word="不看"))
        assert not flow.batch and not flow.collector.rows
        old = read(flow, 500, 1527)[-1]["question"]
        assert w.current.tick == 2
    with journal(folder) as w:
        restored = Stream(w, observe_only=True)
        with pytest.raises(ValueError):
            restored.accept(dict(reply=old["id"], word="脫離"))
        assert all(x["guess"] == "鼓" and "question" not in x for x in read(restored))
        assert w.current.tick == 2


def test_switch_after_durable_write(tmp_path, monkeypatch):
    folder = tmp_path / "stream"
    start(folder, Reader.build(Teacher()))
    entered, release = Event(), Event()
    received = []
    with journal(folder) as w, ThreadPoolExecutor(max_workers=1) as pool:
        flow = Stream(w)
        room = Classroom(flow, pool, received.append)
        original = flow.build
        q = read(flow)[-1]["question"]
        prior = w.current

        def build(old, word):
            result = original(old, word)
            entered.set()
            assert release.wait(5)
            return result

        monkeypatch.setattr(flow, "build", build)
        answer = raw(dict(reply=q["id"], word="搖"))
        room.accept(answer)
        try:
            assert entered.wait(5)
            assert prior != w.current
            room.accept(answer)
            assert received[-1]["event"] == "invalid"
            for i in range(500, 1000):
                room.accept(raw(frame(i)))
            views = received[1:]
            assert len(views) == 20 and all(
                r["sha256"] == prior.digest and not r["guess"] and "question" not in r for r in views
            )
        finally:
            release.set()
        room.join()
        assert received[-1]["event"] == "learned"
        for i in range(1000, 1025):
            room.accept(raw(frame(i)))
        assert received[-1]["guess"] == "搖" and received[-1]["sha256"] == w.current.digest
        assert not flow.failed and not flow.training
        assert unpack(w.current.data) == flow.reader


def test_lost_publication_stops(tmp_path, monkeypatch):
    folder = tmp_path / "stream"
    start(folder, Reader.build(foundation()))
    with journal(folder) as w, ThreadPoolExecutor(max_workers=1) as pool:
        flow = Stream(w)
        room = Classroom(flow, pool, lambda _: None)
        q = read(flow)[-1]["question"]
        old = w.current

        def fail(*a, **k):
            raise OSError("disk")

        monkeypatch.setattr(type(w), "publish", fail)
        room.accept(raw(dict(reply=q["id"], word="測試")))
        with pytest.raises(OSError):
            room.join()
        with pytest.raises(RuntimeError):
            room.accept(raw(frame(500)))
        assert flow.failed and w.current == old
