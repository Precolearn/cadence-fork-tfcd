"""Exercises the actual shared journal, web protocol, and prefix-only recall."""

import http.client
import json
import re
import threading

import pytest

from examples.try_observer import packet, sample
from tfcd import outlook
from tfcd.diary import reading
from tfcd.journal import initialize, journal
from tfcd.lab import Lab, server
from tfcd.life import Mind
from tfcd.motion_data import DURATIONS
from tfcd.observe import Observer
from tfcd.rhythm import Trail, pattern


@pytest.fixture()
def room(tmp_path):
    root = tmp_path / "observations"
    initialize(root)
    with journal(root) as owner:
        yield Lab(owner, 200)


def data(start, count=125):
    return b"".join(packet(sample(i)) for i in range(start, start + count)).decode()


def batch(lab, k, n=125, **options):
    request = dict(
        action="samples",
        op="input",
        sha256=lab.owner.current.digest,
        scale="raw",
        start=k == 0,
        lines=data(k, n),
    )
    return dict(request, **options)


def say(lab, op, **options):
    return lab.apply(dict(action="sensor", op=op, sha256=lab.owner.current.digest, **options))


def opened(lab):
    return lab.apply(dict(action="sensor", op="open"))


def show(lab, begin, end):
    for i in range(begin, end, 5):
        r = lab.apply(batch(lab, 25 * i))
        assert r["seconds"] == i + 5 and not r["physical_authority"]
    return r


def test_answer_recalls_exactly_what_had_been_seen(room):
    assert not opened(room)["initialized"]
    page = show(room, 0, 60)
    old = page["entry"]
    assert old["second"] == 60 and not old["prior"]["nearest"]
    assert "id" not in page["pending"] and old["from_ns"] == "55000000000"
    tick = old["question"]
    before = room.owner.current
    assert opened(Lab(room.owner, 200)) == page
    for op, input_ in [
        ("answer", dict(tick=tick + 1, word="起伏")),
        ("answer", dict(tick=tick, word="*")),
        ("forget", dict(word="起伏")),
        ("say", dict(tick=tick - 1, text="現在呢")),
        ("read", dict(tick=True)),
        ("clear", dict(confirmation="清掉")),
    ]:
        with pytest.raises(ValueError):
            say(room, op, **input_)
        assert room.owner.current is before
    with pytest.raises(ValueError):
        room.apply(batch(room, 1500))
    words = say(room, "answer", tick=tick, word="起伏")
    assert words["counts"] == {"起伏": 1}
    assert not words["pending"] and words["entry"]["prior"] == old["prior"]
    assert words["entry"]["review"]
    later = show(room, 60, 150)
    assert later["entry"]["prior"]["nearest"]["distance"] == 146
    assert not later["entry"]["prior"]["accepted"]
    assert later["entry"]["second"] == 150
    question = later["pending"]["question"]
    assert say(room, "read", tick=tick)["pending"]["question"] == question
    result = say(room, "answer", tick=question, word="揮手")
    assert result["track"]["forecast"]["guess"] == 1
    assert result["track"]["current"] == 2
    current = room.owner.current
    for text, part in [
        ("我教了什麼", "起伏、揮手"),
        ("為什麼", "距離 146"),
        ("如果沒看過那一段呢", "沒有本地示範"),
        ("現在呢", "複習"),
        ("接下來呢", "軀幹達門檻"),
        ("預測依據", "3 次後續"),
        ("為什麼提問", "分數"),
        ("第60秒", "起伏"),
    ]:
        a = say(room, "say", tick=question, text=text)
        assert part in a["answer"]
        assert a["sha256"] == current.digest and a["track"] == result["track"]
        assert room.owner.current is current
    assert "起伏" in room.reply("感知 回想起伏")["text"]
    assert "60 秒" in room.reply("感知 現在呢")["text"]
    assert room.mind.diary is None and room.mind.motion is None
    assert room.owner.current is current
    assert Observer(room.owner).memory == room.mind.senses
    after = say(room, "forget", word="起伏")
    assert after["history"] == [] and after["counts"] == {"揮手": 1}
    assert after["track"] == result["track"] and after["spent"] == 2
    assert "起伏" not in json.dumps(after, ensure_ascii=False)
    assert "起伏".encode() not in room.owner.current.data
    assert "起伏" not in room.reply("感知 我教了什麼")["text"]


def test_shared_journal_and_stale_editor_do_not_overwrite_another_task(room):
    stale = batch(room, 0)
    saved = room.apply(stale)
    d = room.apply(dict(action="diary", op="study", sha256=saved["sha256"]))
    assert d["elapsed"] == 60 and opened(room)["seconds"] == 5
    with pytest.raises(ValueError):
        room.apply(dict(stale, sha256=saved["sha256"]))
    current = room.apply(batch(room, 125))
    assert current["seconds"] == 10
    recovered = Mind.recover(room.owner)
    assert recovered.diary == room.mind.diary
    assert recovered.senses == room.mind.senses
    assert recovered.diary.cursor.stop == 60
    say(room, "clear", confirmation="清除我的觀測")
    assert not opened(room)["initialized"]
    assert Mind.recover(room.owner).diary == recovered.diary
    assert Mind.recover(room.owner).senses is None


def test_bad_chunk_never_enters_an_in_progress_stream(room):
    good = data(0)
    for raw in [
        good.replace('"at_ns":0', '"at_ns":0,"at_ns":0'),
        good + data(125, 1),
        data(0, 24),
        data(0, 7) + data(8, 18),
        data(0, 100) + data(100, 24) + packet(dict(sample(124), leg=[0, 0, 157])).decode(),
        good.replace('"torso"', '"leg"', 1),
        good + " " * 260001,
        good.replace("9.8", "NaN", 1),
    ]:
        before = room.owner.current
        with pytest.raises(ValueError):
            room.apply(batch(room, 0, lines=raw))
        assert before is room.owner.current and room.mind.senses is None
    first = room.apply(batch(room, 0))
    before = room.owner.current
    for extra in (
        dict(start=False, lines=data(1)),
        dict(scale="public"),
        dict(start=1),
        dict(line="x"),
        dict(sha256="stale"),
    ):
        with pytest.raises(ValueError):
            room.apply(batch(room, 125, **extra))
        assert before is room.owner.current and first == opened(room)
    assert show(room, 5, 60)["pending"]["second"] == 60


def test_clock_precision_partial_gap_and_new_session(room):
    base = 1_800_000_000_000_000_001
    data_big = "".join(packet(dict(sample(i), at_ns=base + i * 40_000_000)).decode() for i in range(50))
    v = room.apply(batch(room, 0, lines=data_big))
    assert v["through_ns"] == str(base + 49 * 40_000_000)
    assert v["session"] == 1 and v["states"] == 1
    v = room.apply(batch(room, 0, lines=data(0, 25) + data(125, 25)))
    assert v["session"] == 2 and v["seconds"] == 4 and v["track"]["current"] is None
    v = room.apply(batch(room, 150, 25))
    assert v["track"]["total"] == 2 and v["track"]["recent"][-1]["start"]
    assert not v["track"]["forecast"]["guess"]


def test_question_can_be_skipped_after_restarting_the_owner(room):
    pending = show(room, 0, 60)["pending"]
    other = Lab(room.owner, 201)
    updated = say(other, "answer", tick=pending["question"], word=None)
    assert updated["entry"]["word"] is None and updated["entry"]["closed"]
    assert updated["spent"] == 1 and not updated["pending"] and updated["lessons"] == 0
    with pytest.raises(ValueError):
        say(room, "read", tick=None)
    assert Observer(room.owner).memory.spent == 1


def test_actual_local_http_separates_frame_batches_and_conversation(room):
    with server(room, 0) as app:
        thread = threading.Thread(target=app.serve_forever, args=(0.02,))
        thread.start()

        def send(target, request=None, token=""):
            h = http.client.HTTPConnection("127.0.0.1", app.server_port, timeout=4)
            try:
                if request is None:
                    h.request("GET", target)
                else:
                    h.request(
                        "POST",
                        target,
                        json.dumps(request),
                        {"Content-Type": "application/json", "X-Lab": token},
                    )
                response = h.getresponse()
                return response.status, response.read()
            finally:
                h.close()

        try:
            status, doc = send("/signals.html")
            assert status == 200 and b"__NONCE__" not in doc
            assert send("/signals.js")[0] == send("/signals.css")[0] == 200
            token = re.search(rb'name="token" content="([^"]+)"', doc)[1].decode()
            first = batch(room, 0)
            cmd = dict(action="sensor", op="open")
            assert send("/api", cmd, token)[0] == 200
            assert send("/samples", first)[0] == 403
            assert send("/samples", cmd, token)[0] == 400
            assert send("/api", first, token)[0] == 400
            assert send("/api", batch(room, 0, 25), token)[0] == 400
            assert send("/sound", first, token)[0] == 400
            assert not opened(room)["initialized"]
            status, result = send("/samples", first, token)
            assert status == 200 and json.loads(result) == json.loads(json.dumps(opened(room)))
            assert opened(room)["seconds"] == 5
            assert send("/samples", first, token)[0] == 400
            assert opened(room)["seconds"] == 5
        finally:
            app.shutdown()
            thread.join(timeout=3)


def test_public_forecast_reconstructs_previous_prediction_from_only_its_prefix(room, monkeypatch):
    looked = []

    def limited(person, k):
        assert person == 1 and k < 180
        looked.append(k)
        return reading(person, k)

    outlook.prefix.cache_clear()
    monkeypatch.setattr(outlook, "reading", limited)
    try:
        preview = room.apply(dict(action="diary", op="open"))["outlook"]
        assert preview["forecast"] is None and not looked
        for _ in range(3):
            val = room.apply(dict(action="diary", op="study", sha256=room.owner.current.digest))
        assert val["outlook"]["stop"] == 180
        now = room.owner.current.digest
        assert "第 119 秒" in val["outlook"]["previous"] and "猜中了" in val["outlook"]["previous"]
        first = val["history"][-1]["tick"]
        outlook.prefix.cache_clear()
        looked.clear()
        for text, part in (
            ("接下來呢", "只看到第 1 人第 60 秒"),
            ("上次預測對嗎", "沒有猜中"),
            ("預測依據", "只看到第 1 人第 60 秒"),
        ):
            a = room.apply(dict(action="diary", op="say", sha256=now, tick=first, text=text))
            assert part in a["answer"] and a["outlook"]["stop"] == 60 and not a["physical_authority"]
            assert a["sha256"] == now and max(looked) == 59
    finally:
        outlook.prefix.cache_clear()


def test_public_prefix_at_final_recording_equals_independent_chronological_replay():
    trace = Trail()
    for person, end in enumerate(DURATIONS, 1):
        trace = trace.interrupt()
        for k in range(end):
            trace = trace.step(pattern(reading(person, k), relative=True))
        assert trace == outlook.prefix(person, end)
    assert trace.total == 654 and trace.elapsed == 8278
    with pytest.raises(ValueError):
        outlook.prefix(3, DURATIONS[-1] + 1)
