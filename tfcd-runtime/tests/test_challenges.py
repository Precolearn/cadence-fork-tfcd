import itertools
import json

import pytest

from tfcd.challenges import EXTRA, Challenge, Doubt, exercises, pool, signature, transformation
from tfcd.compare_lab import deck
from tfcd.comparisons import ALL, ANSWERS, Comparisons, Topic
from tfcd.journal import initialize, journal
from tfcd.lab import Lab


def answer(pair):
    x, y = (max(t) - min(t) for t in (pair.left, pair.right))
    return 0 if x == y else 1 if x > y else 2


def lesson(mistakes=()):
    active = deck(200, "chest")
    topic = Topic()
    for j in range(12):
        q = active.question(topic)
        if q is None:
            break
        label = answer(q.pair)
        topic = topic.taught(q.pair, (label + 1) % 3 if j in mistakes else label)
    return topic


def test_exact_history_and_two_error_states_are_not_interchangeable():
    for bits in itertools.product([0, 1], repeat=8):
        state = Doubt()
        for j, x in enumerate(bits):
            state = state.vote(ALL if x else 0)
            cost = bits[: j + 1].count(0)
            assert state.twice == (ALL if cost <= 2 else 0)
            assert state.once == (ALL if cost <= 1 else 0)
            assert state.perfect == (ALL if cost == 0 else 0)
    assert len({p.identity for p in pool()}) == len(pool())
    assert len(signature()) == 64


def test_when_there_is_one_hypothesis_attempt_to_break_its_strict_predictions():
    assert signature(True) != signature(False)
    assert exercises()[: len(pool())] == pool()
    assert len({p.identity for p in exercises()}) == len(exercises())
    for i in range(64):
        bit = 1 << i
        case = Challenge(Doubt(bit, bit, bit))
        for t in range(EXTRA):
            index = case.question
            assert index is not None and index not in case.chosen
            p = exercises()[index]
            y = next(y for y, v in enumerate(p.votes) if v & bit)
            if t >= EXTRA - 3:
                assert y and transformation(index)
            else:
                assert transformation(index) is None
            case = case.accept(y)
        assert case.complete and case.question is None and case.state.twice == bit
        if i in (8, 9):
            assert transformation(case.chosen[-3]) == "時間倒轉"
            p = exercises()[case.chosen[-3]]
            assert p.left == p.right[::-1]


def test_legacy_receipts_reuse_old_question_order_across_restart():
    old = Comparisons({"漣": lesson()}, contrast=False)
    for _ in range(EXTRA):
        review = Challenge.from_topic(old.topic("漣"), old.checks.get("漣", ()), False)
        old = old.check("漣", answer(pool()[review.question]))
    assert Comparisons.read(old.pack()) == old
    assert not old.verified["漣"].contrast
    wrong = old.pack()
    wrong["$checks"][0] = signature(True)
    with pytest.raises(ValueError):
        Comparisons.read(wrong)


def test_additional_answers_restore_range_despite_two_early_errors_and_suspend_incomplete_reviews():
    t = lesson({0, 1})
    assert not t.model.possible & 64
    b = Comparisons({"漣": t})
    for i in range(EXTRA):
        c = Challenge.from_topic(t, b.checks.get("漣", ()))
        idx = c.question
        assert idx is not None and idx not in c.chosen
        pair = exercises()[idx]
        b = b.check("漣", answer(pair))
        assert b.verified["漣"].state.twice & 64
        assert b == Comparisons.read(json.loads(json.dumps(b.pack())))
        if i + 1 < EXTRA:
            assert b.compare(["漣"], pair)["winner"] is None
    assert b.verified["漣"].state.twice == 64
    for q in deck(201, "cart").picks:
        assert b.compare(["漣"], q.pair)["winner"] == ANSWERS[answer(q.pair)]
    with pytest.raises(ValueError):
        b.check("漣", 0)
    with pytest.raises(ValueError):
        b.learn("漣", pool()[1], 2)
    for _ in range(EXTRA):
        b = b.undo("漣")
    assert b == Comparisons({"漣": t}) and b.topic("漣").model == t.model


def test_challenge_book_rejects_corrupt_program_bank_and_invalid_stored_choices():
    b = Comparisons({"濤": lesson()}).check("濤", 1)
    for key, obj in [
        (0, "different"),
        (1, {"錯": [0]}),
        (1, {"濤": [0] * 100}),
        (1, {"濤": [False]}),
        (1, {"濤": [3]}),
        (1, {}),
    ]:
        v = b.pack()
        v["$checks"][key] = obj
        with pytest.raises(ValueError):
            Comparisons.read(v)
    with pytest.raises(ValueError):
        b.check("未學", 1)
    old = b.verified["濤"]
    v = b.pack()
    v["$checks"][2]["濤"] = "00" * 32
    with pytest.raises(ValueError):
        Comparisons.read(v)
    v = b.pack()
    v["$checks"][1]["濤"] = [2]
    with pytest.raises(ValueError):
        Comparisons.read(v)
    c = b.learn("陌", pool()[0], 1)
    assert c.verified["濤"] == old and c.undo("陌") == b


def test_undo_reopens_question_without_accidentally_retaining_authority(tmp_path):
    root = tmp_path / "meaning"
    initialize(root)
    t = lesson()
    with journal(root) as store:
        app = Lab(store, 200)
        app.mind.comparisons = Comparisons({"起伏": t})
        app.mind.clock = len(t.history)
        rev = store.publish(app.mind.clock, app.mind.pack()).digest
        cfg = dict(action="compare", word="起伏", source="leg")
        probe = app.apply(dict(cfg, op="probe", sha256=rev))
        assert probe["question"]["review"] and probe["sha256"] == rev
        q = probe["question"]
        for j in range(8):
            a, b = (max(v["values"]) - min(v["values"]) for v in q["channels"])
            label = "一樣" if a == b else "左" if a > b else "右"
            payload = dict(cfg, op="check", label=label, sha256=rev, identity=q["identity"])
            with pytest.raises(ValueError):
                app.apply(dict(payload, identity="wrong"))
            result = app.apply(payload)
            rev = result["sha256"]
            with pytest.raises(ValueError):
                app.apply(payload)
            assert result["topic"]["checks"] == j + 1
            if j < 7:
                q = result["question"]
        assert (
            "question" not in result and result["topic"]["survivors"] == 1 and result["topic"]["complete"]
        )
        assert "查證後" in app.reply("比較詞 起伏")["text"]
    with journal(root) as store:
        app = Lab(store, 201)
        assert app.mind.comparisons.verified["起伏"].state.twice == 64
        result = app.apply(dict(cfg, op="undo", sha256=rev))
        assert not result["topic"]["complete"]
        assert "尚未完成" in app.reply("比較訊號 起伏 右臂 1 2")["text"]
        nxt = app.apply(dict(cfg, op="help", sha256=result["sha256"]))
        assert nxt["question"] == q
        assert app.token is None and not app.mind.live
