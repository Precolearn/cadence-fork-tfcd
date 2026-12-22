import itertools
import json
import subprocess
import sys

import pytest

from tfcd.journal import initialize, journal
from tfcd.live import OTHER, Evidence, Live, respond


def frames(start, count, value=8.25):
    for index in range(start, start + count):
        yield dict(at_ns=index * 40_000_000, torso=[0, value, 0], arm=[value, 0, 0], leg=[0, 0, value])


def submit(reader, start, count, value=8.25):
    results = []
    for sample in frames(start, count, value):
        reply = reader.accept(sample)
        if reply:
            assert reply["physical_authority"] is False
            results.append(reply)
    return results


def test_choice_is_in_the_past_and_does_not_change_a_prior_decision(tmp_path):
    state = tmp_path / "sensor"
    initialize(state)
    with journal(state) as owner:
        with pytest.raises(ValueError):
            Live(owner)
        r = Live(owner, learn=True, uniform=90)
        original = owner.current.digest
        assert r.ask("記得什麼")["text"] == "還沒有示範。"
        trial = submit(r, 0, 1250)
        assert len(trial) == 50 and all(v["observed"] is None for v in trial)
        q = trial[-1]["question"]
        assert (125 * q["choice"] + 124) * 40_000_000 == q["end_ns"]
        assert r.accept({"ask": "上次動作"})["source"] is None
        answer = dict(answer=q["token"], word="走路")
        for bad in (
            dict(answer="", word="休息"),
            dict(answer=q["token"], word="../"),
            dict(answer=q["token"], word=1),
        ):
            with pytest.raises(ValueError):
                r.accept(bad)
        digest = r.accept(answer)["sha256"]
        assert original != digest and all(v["sha256"] == original for v in trial)
        assert not any(v["observed"] for v in r.history)
        with pytest.raises(ValueError):
            r.accept(answer)
        a, b, c = submit(r, 1250, 75)
        assert [a["stable"], b["stable"], c["stable"]] == [None, "走路", None]
        assert r.ask("上次動作")["source"] == digest
        assert "走路 3 秒" in r.ask("最近一分鐘")["text"]
        assert r.ask("記得什麼")["source"] == digest
        with pytest.raises(ValueError):
            r.accept({"ask": "命令"})
    with journal(state) as owner:
        r = Live(owner)
        assert r.ask("上次動作")["source"] is None and "走路" in r.ask("記得什麼")["text"]
        assert submit(r, 0, 50)[-1]["stable"] == "走路"
        assert owner.current.digest == digest and r.memory.lengths() == [5]


def test_gap_resets_incomplete_spans_history_and_pending_questions(tmp_path):
    state = tmp_path / "sensor"
    initialize(state)
    with journal(state) as owner:
        r = Live(owner, learn=True)
        submit(r, 0, 1149)
        assert len(r.pool) == 9 and r.filled == 24
        a = submit(r, 1150, 125)
        assert a[0]["event"] == "gap" and len(a) == 6
        assert len(r.history) == 5 and len(r.pool) == 0
        q = a[-1]["question"]
        assert q["end_ns"] // 40_000_000 in (*range(124, 1125, 125), 1274)
        assert submit(r, 1276, 1)[0]["event"] == "gap"
        assert not r.history
        with pytest.raises(ValueError):
            r.accept(dict(answer=q["token"], word="站立"))
        b = submit(r, 1277, 2499)
        with pytest.raises(ValueError):
            r.accept(dict(answer=b[49]["question"]["token"], word="站立"))
        r.accept(dict(answer=b[99]["question"]["token"], word="站立"))
        assert submit(r, 3776, 25)[0]["observed"] == "站立"


def test_write_failure_makes_unsaved_change_unavailable(tmp_path, monkeypatch):
    state = tmp_path / "sensor"
    initialize(state)
    with journal(state) as owner:
        r = Live(owner, learn=True)
        q = submit(r, 0, 1250)[-1]["question"]

        def fail(*args):
            raise OSError("disk")

        monkeypatch.setattr(type(owner), "publish", fail)
        with pytest.raises(OSError):
            r.accept(dict(answer=q["token"], word="臥"))
        assert not r.memory.book.lessons
        with pytest.raises(RuntimeError):
            r.accept(next(frames(1250, 1)))
    with journal(state) as owner:
        assert not Live(owner, learn=True).memory.book.lessons


def test_every_confirmation_and_rearming_for_short_streams():
    options = [(None, False), ("A", False), ("A", True), ("B", False), ("B", True)]
    for seq in itertools.product(options, repeat=6):
        gate = Evidence()
        last = None
        for j, (w, strong) in enumerate(seq):
            repeated = j >= 1 and w and seq[j - 1][0] == w
            match = repeated and (seq[j - 1][1] or (j >= 2 and seq[j - 2][0] == w))
            vote, event = gate.push(w, strong)
            assert vote == (w if strong or repeated else None)
            assert event == (w if match and last != w else None)
            if match:
                last = w


def test_reserved_rejection_can_never_become_a_response():
    class Listener:
        def __init__(self):
            self.n = 0

        def reset(self):
            self.n += 1

        def feed(self, r):
            assert r.get("agreement") is None

    listener = Listener()
    for stable in (None, OTHER):
        assert respond(listener, dict(event="observation", agreement=OTHER, stable=stable)) is None
    assert listener.n == 1


def test_jsonl_client_can_reply_query_and_reopen(tmp_path):
    args = [sys.executable, "-m", "tfcd.live", str(tmp_path / "cli")]
    with subprocess.Popen(
        [*args, "--learn"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8"
    ) as app:
        for row in frames(0, 1250):
            print(json.dumps(row), file=app.stdin)
            if (row["at_ns"] // 40_000_000) % 25 == 24:
                app.stdin.flush()
                last = json.loads(app.stdout.readline())
                assert last["observed"] is None
        payload = json.dumps({"answer": last["question"]["token"], "word": "起步"})
        out, _ = app.communicate(payload + '\n{"ask":"記得什麼"}\n', timeout=15)
        assert app.returncode == 0
        learned, reply = map(json.loads, out.splitlines())
        assert learned["lessons"] == 1 and "起步" in reply["text"]
    saved = subprocess.run(
        args,
        input="".join(json.dumps(s) + "\n" for s in frames(0, 50)),
        capture_output=True,
        encoding="utf-8",
        timeout=15,
        check=True,
    )
    o = json.loads(saved.stdout.splitlines()[-1])
    assert o["stable"] == "起步" and o["sha256"] == learned["sha256"]
