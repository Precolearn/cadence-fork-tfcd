"""Round trips, failures and genuine raw frames through the private observation lane."""

import json
import subprocess
import sys
from collections import Counter
from dataclasses import replace

import pytest

from tfcd.journal import MAX_PAYLOAD, initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.motion_stream import calibration
from tfcd.observe import Observer, create
from tfcd.senses import KEEP, SLOTS, Lesson, Senses, index, insert


def sample(i, mask=None):
    if mask is None:
        mask = (0, 1, 2, 1)[i // 250 % 4]

    def site(j):
        return [0 if not (mask >> j & 1) else 2 if i % 2 else -2, 0, 9.8]

    return dict(at_ns=i * 40_000_000, torso=site(0), arm=site(1), leg=site(2))


def advance(stream, start, end):
    return [v for i in range(start, end) if (v := stream.accept(sample(i)))]


def test_first_question_remains_while_flow_continues_and_across_restart(tmp_path):
    directory = tmp_path / "actual"
    initialize(directory)
    with journal(directory) as writer:
        with pytest.raises(ValueError):
            Observer(writer)
        create(writer, Senses())
        with pytest.raises(ValueError):
            create(writer, Senses())
        stream = Observer(writer)
        first = advance(stream, 0, 1500)
        assert len(first) == 60 and not any(r.get("question") for r in first[:-1])
        p = first[-1]["question"]
        assert p["from_ns"] == 55_000_000_000 and p["through_ns"] == 59_960_000_000 and p["choice"]["ask"]
        assert not first[-1]["physical_authority"] and p["prior"]["guess"] is None
        assert p["id"] == Mind.recover(writer).senses.ticket
        more = advance(stream, 1500, 6257)
        assert len(more) == 190 and not any(r.get("question") for r in more)
        final = stream.finish()
        assert final["seconds"] == 250 and final["eligible_seconds"] == 60
        assert final["spent"] == 1 and final["credit"] == 0 and final["pending"] == p
        assert final["dropped_partial_frames"] == 7
        assert b'"torso"' not in writer.current.data and b'"arm"' not in writer.current.data
        record = writer.current
    with journal(directory) as writer:
        stream = Observer(writer)
        assert stream.announce("ready")["pending"] == p
        for obj in (
            {"reply": "f" * 32, "word": "測試"},
            {"reply": p["id"], "word": " "},
            {"reply": p["id"], "word": True},
            {"reply": p["id"], "word": "A", "extra": True},
        ):
            with pytest.raises(ValueError):
                stream.accept(obj)
            assert writer.current == record
        with pytest.raises(ValueError):
            stream.forget("off")
        saved = stream.accept(dict(reply=p["id"], word="探身"))
        assert saved["episode"]["second"] == 60 and saved["words"] == ["探身"]
        assert saved["replay"]["guess"] == "探身" and saved["replay"]["accepted"] is None
        with pytest.raises(ValueError):
            stream.answer(p["id"], "更名")
        with pytest.raises(ValueError):
            stream.accept(sample(1))
        n = advance(stream, 6250, 6300)
        assert n[0]["state"] is None and "outcome" not in n[1] and n[1]["seconds_in_view"] == 2
        assert stream.segment()["session"] == 2
        assert "outcome" not in advance(stream, 0, 50)[-1]
        stream.finish()
        restored = Mind.recover(writer)
        assert restored.senses == stream.memory and restored.motion is None
        assert restored.senses.examples[0].second == 60


def test_gaps_cannot_join_noncontiguous_stretches(tmp_path):
    directory = tmp_path / "gaps"
    initialize(directory)
    with journal(directory) as writer:
        create(writer, Senses())
        stream = Observer(writer)
        advance(stream, 0, 74)
        event = stream.accept(sample(83))
        assert event["event"] == "gap"
        next_ = advance(stream, 84, 108)
        assert len(next_) == 1 and next_[0]["state"] is None and next_[0]["seconds_in_view"] == 1
        assert stream.collector.begin == 83 * 40_000_000
        with pytest.raises(ValueError):
            stream.accept({**sample(108), "arm": [1, 2, float("nan")]})
        r = advance(stream, 108, 158)
        assert r[0]["state"] is None and "outcome" not in r[1]
        assert stream.finish()["eligible_seconds"] == 0
        assert stream.memory.trail.elapsed == 5 and stream.memory.trail.total == 2
        assert all(e.start for e in stream.memory.trail.events)


def test_late_answer_independent_of_latest_state(tmp_path):
    directory = tmp_path / "late"
    initialize(directory)
    with journal(directory) as writer:
        create(writer, Senses())
        stream = Observer(writer)
        p = advance(stream, 0, 1500)[-1]["question"]
        advance(stream, 1500, 2000)
        stream.segment()
        advance(stream, 0, 125)
        assert stream.memory.trail.now == 0
        stream.answer(p["id"], "有動")
        e = stream.memory.examples[-1]
        assert e.code[0] >= 128 and e.second == 60
        assert stream.memory.pages[-1].source == 1 and stream.memory.session == 2
        assert Mind.recover(writer).senses == stream.memory


def test_memory_rolls_over_and_hypothetical_read_is_pure(tmp_path):
    directory = tmp_path / "rolling"
    initialize(directory)
    with journal(directory) as writer:
        create(writer, Senses())
        stream = Observer(writer, changes=True)
        count = 0
        for i in range(1550 * 25):
            output = stream.accept(sample(i))
            if output and "question" in output:
                q = output["question"]
                count += 1
                result = stream.answer(q["id"], ["靜止", "起伏", "揮手"][output["state"]])
                assert result["episode"]["second"] == output["second"]
                if count % 8 == 0:
                    assert stream.memory == Mind.recover(writer).senses
        closing = stream.finish()
        assert count == closing["spent"] and count > 20
        assert len(stream.memory.pages) == KEEP and len(stream.memory.past) == 12
        assert len(stream.memory.trail.events) == 155
        assert stream.memory.trail.forecast().branches
        paid = stream.memory.balance()
        old = writer.current
        with pytest.raises(ValueError):
            stream.forget("不在這裡")
        assert old == writer.current
        assert "揮手" not in stream.forget("揮手")["words"]
        assert stream.memory.balance() == paid and not stream.memory.pages
        assert "揮手" not in writer.current.data.decode()
        assert Mind.recover(writer).senses == stream.memory
        keep = stream.memory
        lab = Lab(writer, 200)
        lab.apply(dict(action="diary", op="study", sha256=writer.current.digest))
        assert keep == Mind.recover(writer).senses and lab.mind.diary.pending is False
        with pytest.raises(RuntimeError):
            stream.accept(sample(0))


def test_bounded_private_reservoir_and_quota():
    values = ()
    for i in range(1, 400):
        name = "動作" + str(i % 24)
        code = tuple((i + j) % 100 for j in range(30))
        values = insert(values, Lesson(i, i * 60, name, code))
        sizes = Counter(v.word for v in values)
        assert len(values) <= SLOTS and len(sizes) == min(i, 24)
        assert max(sizes.values()) <= 16 and values[-1].tick == i
    assert len(values) == 96 and len(index(values).words) == 24
    with pytest.raises(ValueError):
        insert(values, Lesson(401, 24100, "額外", values[0].code))
    repeated = ()
    for j in range(17):
        repeated = insert(repeated, Lesson(j + 1, j + 1, "重複", values[0].code))
    assert len(repeated) == 16 and repeated[0].tick == 2


def test_equivalent_consecutive_and_change_only_readout(tmp_path):
    results = []
    for changes in (False, True):
        store = tmp_path / str(changes)
        initialize(store)
        with journal(store) as writer:
            create(writer, Senses(scale="public"))
            stream = Observer(writer, changes=changes)
            n = 0
            for i in range(6250):
                r = stream.accept(sample(i))
                if r:
                    n += 1
                if r and r.get("question"):
                    stream.answer(r["question"]["id"], None)
            stream.finish()
            assert len(writer.current.data) < MAX_PAYLOAD
            assert stream.memory == Mind.recover(writer).senses and not stream.memory.examples
            results.append((n, writer.current.data))
    assert results[0][0] == 250 and results[1][0] < 60 and results[0][1] == results[1][1]


def test_changed_memory_and_sequence_rejected(tmp_path):
    store = tmp_path / "corrupt"
    initialize(store)
    with journal(store) as writer:
        create(writer, Senses())
        stream = Observer(writer)
        for i in range(250 * 25):
            output = stream.accept(sample(i))
            if output and "question" in output:
                stream.answer(output["question"]["id"], "轉" + str(i))
        stream.finish()
        memory = stream.memory
        assert len(memory.pages) >= 2
        assert Senses.read(json.loads(json.dumps(memory.pack())), stream.mind.clock) == memory
        for path, bad in [
            (("schema",), "new"),
            (("through",), False),
            (("scale",), "unknown"),
            (("bank",), "private"),
            (("current",), []),
            (("ticket",), "0" * 32),
            (("lessons", 0, 2), "換名"),
            (("lessons", 0, 1), 1),
            (("pages", 0, 3), 0),
            (("pages", 0, 6), -1),
            (("pages", 0, 9), 0),
            (("pages", 1, 8), []),
            (("observed",), 251),
            (("spent",), 99),
            (("past",), [[0] * 30]),
            (("session",), False),
            (("trail", 2, 0, 2), False),
        ]:
            row = json.loads(json.dumps(memory.pack()))
            target = row
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] = bad
            with pytest.raises(ValueError):
                Senses.read(row, stream.mind.clock)


def test_failed_publish_requires_reopen(tmp_path, monkeypatch):
    root = tmp_path / "failure"
    initialize(root)
    with journal(root) as writer:
        create(writer, Senses())
        stream = Observer(writer)
        q = advance(stream, 0, 1500)[-1]["question"]
        old = writer.current

        def fail(*args, **kw):
            raise OSError("disk full")

        monkeypatch.setattr(type(writer), "publish", fail)
        with pytest.raises(OSError):
            stream.answer(q["id"], "伸展")
        assert stream.failed and old == writer.current and stream.memory.pending is not None
        for call in (
            lambda: stream.accept(sample(1500)),
            stream.finish,
            lambda: stream.answer(q["id"], None),
        ):
            with pytest.raises(RuntimeError):
                call()


def test_calibration_and_no_donor_labels(tmp_path):
    data = []
    for j, name in enumerate(("站立", "坐姿", "躺臥", "步行")):
        data.append(json.dumps(dict(reference=name)).encode())
        for i in range(75):
            v = [0.0, 0.0, 0.0]
            v[j % 3] = 9.8 + (i * 7 % 23 - 12) / 5
            data.append(json.dumps(dict(at_ns=i * 40000000, arm=v, leg=v, torso=v)).encode())
    points = calibration(data).landmarks.points
    m = Senses(scale="personal", calibration=points)
    assert not m.examples
    assert m == Senses.read(json.loads(json.dumps(m.pack())), 1)
    with pytest.raises(ValueError):
        replace(m, calibration=(points[0],) * 4).anchors()
    with pytest.raises(ValueError):
        replace(m, scale="raw").anchors()


def test_cli_saves_unanswered_question_and_restarts(tmp_path):
    root = tmp_path / "cli"

    def go(*args, body=""):
        p = subprocess.run(
            [sys.executable, "-m", "tfcd.observe", "--store", str(root), *args],
            input=body,
            text=True,
            capture_output=True,
            timeout=12,
            check=True,
        )
        return [json.loads(s) for s in p.stdout.splitlines()]

    seq = "".join(json.dumps(sample(i)) + "\n" for i in range(1500))
    first = go("--new", "raw", "--changes", body=seq)
    q = first[-1]["pending"]
    assert go("--status")[0]["pending"] == q
    s = go(body=json.dumps(dict(reply=q["id"], word="有動")) + "\n")
    assert s[-1]["lessons"] == 1 and s[1]["episode"]["word"] == "有動"
    rows = go(body='{"x":1,"x":2}\n' + json.dumps(dict(reply=q["id"], word="錯誤")) + "\n")
    assert rows[1]["event"] == rows[2]["event"] == "invalid" and rows[-1]["words"] == ["有動"]
    assert go("--forget", "有動")[-1]["lessons"] == 0
