import hashlib
import json
import struct

import numpy as np
import pytest

from tfcd.field import BATCH, CAP, DIM, PER_WORD, Lexicon, encode
from tfcd.field_stream import FieldStream, replay
from tfcd.journal import MAX_PAYLOAD, initialize, journal
from tfcd.lab import Lab


def test_question_only_sees_the_present_block():
    pts = np.zeros((BATCH, DIM))
    pts[6:] = 2
    book = Lexicon()
    first = book.select(pts)
    assert first.index < 6
    book.teach("左", np.zeros((3, DIM)))
    record = book.pack()
    next_one = book.select(pts)
    assert next_one.index >= 6 and next_one.gain > 3.99
    assert book.guess("leg", pts[7]).word is None
    assert book.pack() == record
    book.teach("乙", np.zeros((3, DIM)))
    assert book.guess("leg", pts[0]).word is None


def test_memory_budget_consolidates_in_class_only():
    rng = np.random.default_rng(33)
    book = Lexicon()
    for j in range(CAP):
        for _ in range(PER_WORD + 3):
            book.teach("觀測" + str(j), rng.normal(0, 1, (3, DIM)))
        if not j:
            first = [item.vector.copy() for item in book.groups["觀測0"]]
    assert book.slots == PER_WORD * CAP and book.lessons == CAP * (PER_WORD + 3)
    for v, w in zip(first, book.groups["觀測0"], strict=True):
        assert np.array_equal(v, w.vector)
    packed = book.pack()
    assert len(packed) <= MAX_PAYLOAD and Lexicon.restore(packed).pack() == packed
    with pytest.raises(ValueError):
        book.teach("新類別", np.zeros((3, DIM)))
    assert book.pack() == packed
    with pytest.raises(ValueError):
        Lexicon.restore(packed[:-1])
    for idx in [0, 8, len(packed) - 33]:
        b = bytearray(packed[:-32])
        b[idx] ^= 1
        with pytest.raises(ValueError):
            Lexicon.restore(bytes(b) + packed[-32:])
    i = 10 + struct.unpack_from("<H", packed, 8)[0]
    b = packed[:i] + struct.pack("<f", float("nan")) + packed[i + 4 : -32]
    with pytest.raises(ValueError):
        Lexicon.restore(b + hashlib.sha256(b).digest())


def feed(receiver, offset=0):
    output = []
    for i in range(1250):
        msg = {"at_ns": (i + offset) * 40_000_000, **{k: [0, 0, 9.8] for k in receiver.channels}}
        result = receiver.accept(msg)
        if result is not None:
            output.append(result)
    assert len(output) == 10 and all("question" not in v for v in output[:-1])
    return output[-1]


@pytest.mark.parametrize("triple", [True, False])
def test_stream_prequential_teach_reads_back_only_durable_words(tmp_path, triple):
    d = tmp_path / "journal"
    initialize(d)
    with journal(d) as owner:
        stream = FieldStream(owner, triple=triple)
        last = feed(stream)
        assert last["observations"]["torso"]["nearest"] is None
        old = owner.current.digest
        token = last["question"]["token"]
        for bad in ({"answer": "stale", "word": "站立"}, {"answer": token, "word": "<data>"}):
            with pytest.raises(ValueError):
                stream.accept(bad)
        assert old == owner.current.digest
        reason = stream.accept({"ask": "為什麼問"})
        assert "第 " in reason["text"]
        a = stream.accept({"answer": token, "word": "站立"})
        assert a["lessons"] == 1 and a["operation"] == "new"
        assert stream.accept({"ask": "上次動作"})["observed_sha256"] == old
        with pytest.raises(ValueError):
            stream.accept({"answer": token, "word": "坐著"})
        assert stream.accept({"ask": "回想 站立"})["lessons"] == 1
    with journal(d) as owner:
        with pytest.raises(ValueError):
            FieldStream(owner, triple=not triple)
        stream = FieldStream(owner, triple=triple)
        assert stream.pending is None and stream.last is None
        assert stream.accept({"ask": "學會哪些詞"})["text"] == "站立"
        with pytest.raises(ValueError):
            stream.accept({"answer": token, "word": "跳躍"})
        result = feed(stream)
        assert all(v["word"] == "站立" for v in result["observations"].values())
        assert owner.current.digest == a["sha256"]


def test_gap_invalidates_an_unanswered_question(tmp_path):
    d = tmp_path / "questions"
    initialize(d)
    with journal(d) as owner:
        stream = FieldStream(owner)
        earlier = feed(stream)
        later = feed(stream, 1250)
        with pytest.raises(ValueError):
            stream.accept({"answer": earlier["question"]["token"], "word": "上"})
        assert stream.accept({"at_ns": 3000 * 40_000_000, "torso": [0, 0, 0]})["event"] == "gap"
        with pytest.raises(ValueError):
            stream.accept({"answer": later["question"]["token"], "word": "下"})
        for bad in (
            {"at_ns": 0, "torso": [0, 0, 0]},
            {"at_ns": 10**12, "torso": [0, False, 0]},
            {"at_ns": 10**12, "torso": [0, float("nan"), 0]},
            {"at_ns": 10**12, "arm": [0, 0, 0]},
        ):
            with pytest.raises(ValueError):
                stream.accept(bad)
        assert owner.current.tick == 0 and stream.pending is None and not stream.block


def test_bad_geometry():
    with pytest.raises(ValueError):
        encode(np.zeros(80))
    with pytest.raises(ValueError):
        Lexicon().teach("非法", np.zeros((1, DIM)))
    with pytest.raises(ValueError):
        Lexicon().select(np.zeros((BATCH - 1, DIM)))
    with pytest.raises(ValueError):
        Lexicon(("leg",))


def test_classroom_read_only_and_no_lookahead(tmp_path):
    empty = replay(0)
    assert not empty["words"] and "word" not in empty["upcoming"]
    before = replay(5)
    after = replay(6)
    assert before["history"] == after["history"][:5]
    assert before["upcoming"]["index"] == after["history"][5]["index"]
    assert after["seen"] == 60
    with pytest.raises(ValueError):
        replay(True)
    with pytest.raises(ValueError):
        replay(19)
    d = tmp_path / "main"
    initialize(d)
    with journal(d) as owner:
        lab = Lab(owner, 200)
        lab.train("track")
        digest = owner.current.digest
        with pytest.raises(ValueError):
            lab.apply({"action": "field", "lessons": 5, "labels": []})
        result = lab.apply({"action": "field", "lessons": 18})["field"]
        assert not result["physical_authority"] and result["upcoming"] is None
        assert all(v["accepted"] + v["wrong"] + v["refused"] == 180 for v in result["tests"])
        assert result["slots"] <= 18 and len(result["words"]) == 6
        assert owner.current.digest == digest
        assert json.loads(json.dumps(result, allow_nan=False)) == replay(18)


def test_majority_all_cases():
    from collections import Counter
    from itertools import product

    from tfcd.field_stream import agreement

    for a, b, c in product((None, "左", "右", "上"), repeat=3):
        voted = Counter(w for w in (a, b, c) if w)
        expected = next((w for w, t in voted.items() if t >= 2), None)
        assert agreement(a, b, c) == expected
        if a == b:
            assert agreement(a, b) == expected


def test_delayed_votes_can_teach_the_same_history(tmp_path):
    for name in ("full", "delayed"):
        initialize(tmp_path / name)
    with journal(tmp_path / "full") as a, journal(tmp_path / "delayed") as b:
        paid = FieldStream(a, triple=True)
        learner = FieldStream(b, triple=True, deferred=True)
        for offset in (0, 1250):
            full = feed(paid, offset)
            late = feed(learner, offset)
            assert full["agreement"] == late["agreement"]
            assert (
                late["deferred"]
                and "arm" not in late["observations"]
                and late["completed_arm_for_question"]
            )
            assert not learner.saved
            assert full["question"]["clip"] == late["question"]["clip"]
            for agent, out in ((paid, full), (learner, late)):
                agent.accept({"answer": out["question"]["token"], "word": "靜止"})
            assert a.current.encode() == b.current.encode()
        assert learner.accept({"ask": "上次動作"})["text"].endswith("這一段的判斷不用右臂投票。")
