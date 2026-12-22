"""Causal public observations, replayable questions and corrections shared with the dictionary."""

import json
import subprocess
import sys
from dataclasses import replace

import pytest

from tfcd.daybook import details, heard, view
from tfcd.diary import PAGES, POOL, Cursor, Diary, context, outcome, pool
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.motion_book import MotionBook
from tfcd.motion_data import DURATIONS
from tfcd.reminisce import question, verdict


def send(lab, op, **extra):
    base = dict(action="diary", op=op)
    if op != "open":
        base["sha256"] = lab.owner.current.digest
    return lab.apply({**base, **extra})


def motion(lab, op, **kw):
    return lab.apply(
        dict(action="motion", op=op, person=1, start=768, sha256=lab.owner.current.digest, **kw)
    )


def series(n):
    day, book = Diary(), MotionBook()
    for t in range(1, n + 1):
        day, book = heard(day, book, t, "study")
    return day, book


def packed(day):
    return json.loads(json.dumps(day.pack()))


def test_previews_and_public_marks_are_distinct(tmp_path):
    root = tmp_path / "shared"
    initialize(root)
    with journal(root) as owner:
        lab = Lab(owner, 200)
        s = send(lab, "open")
        assert s["preview"] and s["series"] and not s["elapsed"] and not s["lessons"]
        assert s["physical_authority"] is False and not owner.current.tick
        r = send(lab, "pause")
        q = r["entry"]
        assert r["pending"] == q["tick"] == 1 and r["credit"] == 0 and r["spent"] == 1
        assert q["result"] == "open" and q["word"] is None and "reference" not in q
        assert q["observed"]["guess"] is None and q["question"]["ask"]
        current = owner.current
        for op, kw in [
            ("pause", {}),
            ("study", {}),
            ("again", {}),
            ("passed", dict(tick=False)),
            ("custom", dict(tick=1, word="換 名")),
            ("custom", dict(tick=1, word="abc", extra=True)),
            ("public", dict(tick=2)),
            ("public", dict(tick=1, sha256=s["sha256"])),
            ("say", dict(tick=1, text="")),
            ("say", dict(tick=1, text="一" * 129)),
            ("read", dict(tick=True)),
            ("read", dict(tick=999)),
            ("unknown", {}),
        ]:
            with pytest.raises(ValueError):
                send(lab, op, **kw)
            assert owner.current == current
        assert send(lab, "say", tick=1, text="為什麼提問？")["entry"] == q
        assert owner.current == current
    with journal(root) as owner:
        lab = Lab(owner, 200)
        assert send(lab, "open") == r
        a = send(lab, "public", tick=1)
        assert a["entry"]["result"] == "absent" and a["lessons"] == 0 and not a["pending"]
        assert a["spent"] == 1 and a["entry"]["completed"] == 2
        assert send(lab, "study")["entry"]["result"] == "absent"
        saved = send(lab, "study")
        assert saved["entry"]["word"] == "站立" and saved["words"] == {"站立": 1}
        assert saved["entry"]["after"]["accepted"] is None
        assert lab.mind.pack() == owner.current.data


def test_custom_and_dictionary_edit_cancel_pending_and_forget(tmp_path):
    root = tmp_path / "teach"
    initialize(root)
    with journal(root) as owner:
        lab = Lab(owner, 200)
        p = send(lab, "pause")
        r = send(lab, "custom", tick=p["pending"], word="踏雲")
        assert r["entry"]["result"] == "custom"
        assert lab.mind.motion.examples[-1].word == "踏雲"
        assert not lab.mind.motion.examples[-1].teacher
        assert "踏雲" in lab.reply("動作詞 踏雲？")["text"]
        p = send(lab, "pause")
        chosen = lab.apply(dict(action="motion", op="look", person=1, start=768))["query"]["slot"]
        motion(lab, "teach", slot=chosen, word="轉身")
        history = send(lab, "open")
        assert history["entry"]["result"] == "changed" and not history["pending"]
        assert history["words"] == {"轉身": 1, "踏雲": 1}
        assert history["spent"] == p["spent"]
        with pytest.raises(ValueError):
            send(lab, "passed", tick=p["pending"])
        assert Mind.recover(owner).pack() == lab.mind.pack()
        motion(lab, "forget", word="踏雲")
        r = send(lab, "open")
        assert not r["history"] and r["words"] == {"轉身": 1}
        assert "踏雲" not in owner.current.data.decode()
        assert Mind.recover(owner).diary.cursor.spent == 2


def test_manual_priority_and_full_class():
    at = Cursor(1, 1, 180)
    same = MotionBook().taught(1, 1, 179, "伸展")
    assert outcome(same, at, "public", 2, None) == (same, "protected", None)
    old = MotionBook()
    for t in range(1, 17):
        old = old.taught(t, 1, t, "站立")
    assert outcome(old, at, "public", 17, None) == (old, "protected", None)
    many = MotionBook()
    for t in range(1, 18):
        many = many.taught(t, 1, t, "名字" + str(t))
    assert outcome(many, Cursor(1, 1, 1115), "public", 18, None) == (many, "protected", None)
    # A known donor word still fits when the union has reached the cap.
    assert outcome(many, at, "public", 18, None)[1] == "public"
    with pytest.raises(ValueError):
        outcome(old, at, "passed", 17, "偷偷改名")
    with pytest.raises(ValueError):
        outcome(old, at, "public", 17, "偷偷改名")


def test_slicing_does_not_change_next_question():
    long, small = Diary(), Diary()
    b = MotionBook()
    for t in range(1, 15):
        long = long.advance(t, b)
        while not small.pending:
            small = small.advance(t, b, seconds=5)
        assert small == long
        assert small.pages[-1].evidence().ask
        assert small.pages[-1].at.stop >= small.cursor.spent * 60
        long, after = long.reply(b, t, "public")
        small, other = small.reply(b, t, "public")
        assert after == other
        b = after
    for seconds in (0, -5, 241, 245, 7, True):
        with pytest.raises(ValueError):
            long.advance(16, b, seconds=seconds)


def test_replay_does_not_overwrite_observation_or_guess(tmp_path):
    root = tmp_path / "repeat"
    initialize(root)
    with journal(root) as owner:
        lab = Lab(owner, 200)
        for t in range(1, 34):
            s = send(lab, "study")
            if t == 7:
                e = s["entry"]
                assert e["revision"] and e["observed"]["guess"] == "站立"
                assert e["observed"]["accepted"] is None and e["after"]["accepted"] == "躺臥"
        e = s["entry"]
        assert e["revision"] and e["stop"] == 1980 and e["word"] == "跑步"
        assert e["observed"]["guess"] == "慢跑" and e["observed"]["distance"] == 107
        assert e["observed"]["accepted"] is None and e["without"]["guess"] == "步行"
        assert e["without"]["removed"] == e["observed"]["source"]
        assert e["now"]["accepted"] == "跑步" and e["replay"]
        r = owner.current
        for text, answer in (
            ("哪次猜錯？", "慢跑"),
            ("為什麼？", "107"),
            ("為什麼提問？", "門檻"),
            ("如果沒看過那一段呢？", "步行"),
            ("現在呢？", "複習"),
            ("如果沒學過跑步呢？", "仍在"),
            ("用途", "沒有對應"),
            ("想飛到月球", "只能根據日誌"),
            ("下一題", "邊界"),
            ("何時學會跑步", "1980"),
        ):
            a = lab.reply("日誌 " + text)
            assert a["tick"] == 33 and not a["physical_authority"]
            assert answer in a["text"] and r == owner.current
        assert lab.reply("日誌 上一題")["tick"] == 32
        assert lab.reply("日誌 為什麼")["tick"] == 32
        assert lab.reply("日誌 第1人第420秒 當時呢")["tick"] == 7
        assert "躺臥" in lab.reply("日誌 為什麼改口")["text"]
        assert send(lab, "read", tick=7)["entry"]["observed"]["guess"] == "站立"
        assert "找不到" in lab.reply("日誌 回想不存在")["text"]
        assert "沒有這個名稱" in lab.reply("日誌 沒學過大象呢")["text"]
        assert "兩次" in lab.reply("日誌 比較步行和跑步")["text"]
        assert owner.current == r
        with pytest.raises(ValueError):
            send(lab, "read", tick=1)
        send(lab, "study")
        assert lab.reply("日誌 為什麼")["tick"] == 34


def test_restart_entire_cycle_and_expiry(tmp_path):
    day, book = Diary(), MotionBook()
    n = 0
    counts = [0] * 3
    while not day.cursor.finished:
        n += 1
        day, book = heard(day, book, n, "study")
        if day.pages[-1].tick == n:
            counts[day.cursor.person - 1] += 1
        assert len(day.pages) <= PAGES and len(pool(day.pages)) <= POOL
        if n % 20 == 0 or day.cursor.stop == day.cursor.length:
            assert Diary.read(packed(day), n, book) == day
    assert n == 139 and sum(counts) == 136 and len(book.examples) == 29
    assert [t // 60 for t in DURATIONS] == counts and len(day.pages) == 32
    assert day.cursor.stop == 2442
    with pytest.raises(ValueError):
        day.advance(n + 1, book)
    new = day.again()
    assert new.cursor == Cursor(cycle=2) and new.pages == day.pages
    assert Diary.read(packed(new), n + 1, book) == new
    assert "不在日誌" in question(new, book, None, "為什麼", 1)[0]
    root = tmp_path / "cycle"
    initialize(root)
    with journal(root) as owner:
        owner.publish(n, Mind(clock=n, diary=day, motion=book).pack())
        lab = Lab(owner, 200)
        restart = send(lab, "again")
        assert restart["cycle"] == 2 and restart["preview"] and restart["entry"] is None
        assert restart["elapsed"] == restart["credit"] == restart["spent"] == 0
        assert view(lab, new.pages[-1].tick)["entry"]["cycle"] == 1
        assert send(lab, "pause")["entry"]["cycle"] == 2
        assert Mind.recover(owner).pack() == lab.mind.pack()


def test_recover_rejects_changed_time_teacher_credit_or_lesson():
    day, b = series(10)
    assert Diary.read(packed(day), 10, b) == day
    for path, bad in [
        (("source",), {}),
        (("cursor", 0), 200),
        (("cursor", 1), True),
        (("cursor", 2), 599),
        (("cursor", 3), 9),
        (("cursor", 4, 0), 65),
        (("pages", 0, 0), True),
        (("pages", 1, 1, 2), 60),
        (("pages", 1, 3), "custom"),
        (("pages", 2, 5), "慢跑"),
        (("pages", 3, 2), []),
        (("pages", 3, 2), [1]),
        (("pages", 6, 4), 5),
        (("pages", 9, 3), "open"),
        (("pages", 9, 5), "伸展"),
        (("lessons", 0, 3), "偷換"),
        (("lessons", 0, 4), False),
    ]:
        raw = packed(day)
        target = raw
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = bad
        with pytest.raises(ValueError):
            Diary.read(raw, 10, b)
    with pytest.raises(ValueError):
        Diary.read(packed(day), 10, MotionBook())
    raw = packed(day)
    raw["lessons"].append([8, 1, 0, "多餘", False])
    with pytest.raises(ValueError):
        Diary.read(raw, 10, b)
    pending = day.advance(11, b)
    alternate = b.taught(12, 1, 0, "甲")
    with pytest.raises(ValueError):
        Diary.read(packed(pending), 12, alternate)
    with pytest.raises(ValueError):
        pending.reply(alternate, 12, "passed")


def test_previous_counters_can_drop_only_old_history():
    old = Cursor(1, 1, 780, 13, tuple(range(120, 781, 60)))
    assert old.follows(old)
    new = Cursor(1, 1, 840, 14, tuple(range(180, 841, 60)))
    assert new.follows(old)
    assert not old.follows(new)
    assert not replace(new, questions=(185, *new.questions[1:])).follows(old)
    assert not replace(new, questions=(*new.questions[:-1], 845), stop=845).follows(
        replace(old, stop=850)
    )


def test_no_false_claim_of_revision_when_equal_distances():
    # Two distinct real observations share a quantized representation.
    old = MotionBook().taught(1, 2, 1033, "轉身")
    start = Cursor(1, 2, 1030, 13, tuple(range(120, 781, 60)))
    pending = Diary(start).advance(2, old, seconds=5)
    day, b = pending.reply(old, 3, "custom", "回頭")
    page = day.pages[-1]
    assert verdict(page, old.examples).guess == "轉身"
    assert verdict(page, b.examples).distance == 0 and len(context(2, page.at.stop)) == 30
    record = details(page, b)
    assert record["after"]["guess"] is None and record["after"]["rival"] == 0
    assert not record["revision"]


def test_failed_commit_keeps_old_state_and_requires_reopening(tmp_path, monkeypatch):
    root = tmp_path / "failure"
    initialize(root)
    with journal(root) as owner:
        lab = Lab(owner, 200)
        before = owner.current

        def broken(*_, **kw):
            raise OSError("write failed")

        monkeypatch.setattr(type(owner), "publish", broken)
        with pytest.raises(OSError):
            send(lab, "study")
        assert lab.revoked and owner.current == before and lab.mind.diary is None
        with pytest.raises(RuntimeError):
            send(lab, "open")


def test_cli_reopens_and_does_not_consume_stdin(tmp_path):
    where = tmp_path / "cli"

    def invoke(*args):
        got = subprocess.run(
            [sys.executable, "-m", "tfcd.lab", "--store", str(where), *args],
            input="不能讀進來\n",
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        return [json.loads(x) for x in got.stdout.splitlines()]

    assert len(invoke("--diary", "3")) == 3
    with journal(where) as owner:
        before = owner.current
        assert Mind.recover(owner).models == {}
    [a] = invoke("--ask", "日誌 回想站立")
    assert "站立" in a["text"] and a["tick"] == 3 and not a["physical_authority"]
    with journal(where) as owner:
        assert owner.current == before
    assert invoke("--diary", "1")[0]["entry"] == 4
