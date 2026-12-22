import itertools
import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.live import Evidence
from tfcd.notices import POLICIES, Notices, Vote
from tfcd.pulse import Memory
from tfcd.response import Listener


def frame(i, word="手勢", power=2, agreement=True, sensor="a", *, sec=None):
    return Vote(
        i,
        (sec if sec is not None else i) * 1_000_000_000,
        sensor * 64,
        word,
        power,
        word if agreement else None,
    )


def accept(n, v, listener=None):
    answer = n.apply(v.message(), listener)
    assert not answer["physical_authority"]
    return answer


def test_exhaustive_same_votes_and_rejections():
    alphabet = (("手勢", 1), ("手勢", 2), ("站立", 1), ("其他", 2), (None, 0))
    for seq in itertools.product(alphabet, repeat=5):
        source = Evidence()
        filters = {p: Notices(p) for p in POLICIES}
        for i, (word, power) in enumerate(seq, 1):
            ok, stable = source.push(word, power == 2)
            vote = frame(i, word, power, ok is not None)
            ordinary = accept(filters["usual"], vote)
            assert ordinary["notice"] == (None if stable == "其他" else stable)
            for p in ("quiet", "quorum", "cautious"):
                out = accept(filters[p], vote)
                if out["notice"]:
                    assert out["notice"] == word and word not in ("其他", None)
                    assert ok == word and i > 1
                    if p != "quiet":
                        assert i >= 4 and out["support"] >= 4 and out["strong_support"] >= 1


def test_exact_boundary_of_quiet_time_and_gap():
    n = Notices("cautious")
    assert n.report()["at_ns"] is None
    for i in range(1, 5):
        r = accept(n, frame(i))
    assert r["notice"] == "手勢"
    old = n.report()
    n.apply(dict(event="gap"))
    for i in range(5, 9):
        r = accept(n, frame(i, sec=33 + i - 5))
    assert r["delivery"] == "quiet" and n.total == 1
    assert n.report() == old
    n.apply(dict(event="gap"))
    for i in range(9, 13):
        r = accept(n, frame(i, sec=66 + i - 9))
    assert r["notice"] == "手勢" and n.total == 2
    for i in range(13, 17):
        r = accept(n, frame(i, "端坐", sec=70 + i - 13))
    assert r["notice"] == "端坐" and n.total == 3
    assert "端坐" in n.report()["text"]
    assert len(n.votes) == 7


@pytest.mark.parametrize("transition", ["gap", "taught", "different_digest"])
def test_gap_and_new_knowledge_never_complete_the_previous_evidence(transition):
    notices = Notices("cautious")
    for i in (1, 2, 3):
        assert accept(notices, frame(i))["notice"] is None
    if transition != "different_digest":
        notices.apply(dict(event=transition))
    for i in (4, 5, 6, 7):
        result = accept(notices, frame(i, sensor="a" if transition == "gap" else "b"))
        assert result["support"] == i - 3
        assert bool(result["notice"]) == (i == 7)


def test_invalid_inputs_and_weak_votes_cannot_trigger():
    with pytest.raises(ValueError):
        Notices("switch")
    n = Notices("quorum")
    for i in range(1, 20):
        assert not accept(n, frame(i, power=1, agreement=i != 1))["notice"]
    with pytest.raises(ValueError):
        accept(n, frame(19))
    with pytest.raises(ValueError):
        accept(n, frame(21))
    with pytest.raises(ValueError):
        accept(n, replace(frame(20), agreement="另一個"))
    with pytest.raises(ValueError):
        n.apply({**frame(20).message(), "physical_authority": True})
    assert not n.latest and not n.total


def test_only_real_confirmations_reach_the_optional_simulator(tmp_path):
    store = tmp_path / "lab"
    initialize(store)
    with journal(store) as owner:
        responder = Listener(Lab(owner, 200), 1)
        n = Notices("cautious")
        for i in (1, 2, 3):
            assert "response" not in accept(n, frame(i), responder)
        reply = accept(n, frame(4), responder)["response"]
        assert reply["clip"] == 4 and reply["word"] == "手勢"
        assert reply["status"] == "unmapped" and not reply["moved"] and not reply["physical_authority"]
        assert responder.previous == (4, "手勢", "a" * 64) and responder.remaining == 1
        n.apply(dict(event="gap"), responder)
        assert responder.previous is None
        for i in range(5, 12):
            assert "response" not in accept(n, frame(i), responder)
        assert not owner.current.tick


def test_jsonl_delays_notifications_without_altering_recognition(tmp_path):
    store = tmp_path / "stored"
    initialize(store)
    with journal(store) as owner:
        m = Memory()
        m.teach("靜止", np.full((125, 3, 3), 3.0))
        owner.publish(1, m.pack())
        expected = owner.current.digest
    inp = [
        dict(at_ns=i * 10_000_000, **{n: [3.0, 3.0, 3.0] for n in ("torso", "arm", "leg")})
        for i in range(400)
    ]
    inp.append({"ask": "最近通知"})
    app = subprocess.run(
        [sys.executable, "-m", "tfcd.live", str(store), "--notices", "cautious", "--from-100hz"],
        input="".join(json.dumps(x) + "\n" for x in inp),
        text=True,
        capture_output=True,
        check=True,
        timeout=20,
    )
    a, b, c, d, r = [json.loads(v) for v in app.stdout.splitlines()]
    assert b["stable"] == "靜止" and not a["notice"] and not b["notice"] and not c["notice"]
    assert d["notice"] == "靜止" and d["at_ns"] == 3_990_000_000
    assert d["sha256"] == expected == r["source"] == r["sha256"]
    assert "第 4 個完整秒" in r["text"] and "靜止" in r["text"] and not r["physical_authority"]
