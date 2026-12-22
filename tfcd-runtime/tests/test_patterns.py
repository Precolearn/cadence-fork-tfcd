"""Exercise the public language, journal and simulator together."""

import itertools
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from examples.try_observer import packet, sample
from tfcd import roam
from tfcd.induction import Model
from tfcd.intervention import Interventions
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.pattern_action import COURSES, advance, teach, try_goal
from tfcd.pattern_book import LIMIT, WORDS, Concept, Goal, PatternBook
from tfcd.pattern_review import Review
from tfcd.pattern_samples import example, pool, scenes
from tfcd.pattern_search import search
from tfcd.pattern_words import answer, check, reply
from tfcd.patterns import SHAPES, Meaning, catalogue, shape
from tfcd.worlds import NAMES, Plant


@pytest.fixture()
def local(tmp_path, monkeypatch):
    def deterministic(seed, **kwargs):
        return Interventions(seed, randomize=False, **kwargs)

    monkeypatch.setattr("tfcd.continuity.Interventions", deterministic)
    root = tmp_path / "store"
    initialize(root)
    with journal(root) as owner:
        yield Lab(owner, 200)


def lesson(lab, word):
    while lab.mind.patterns.get(word).ask():
        teach(lab, word, COURSES[word])
    return lab.mind.patterns.get(word)


def update(lab, op, **extra):
    command = dict(action="pattern", op=op, **extra)
    if op != "open":
        command.setdefault("sha256", lab.owner.current.digest)
    return lab.apply(command)


def manual(lab, name="環", wrong=()):
    page = update(lab, "read", word=name)
    while q := page["question"]:
        key = q["key"]
        y = example("home", pool()[key]) ^ (len(page["examples"]) + 1 in wrong)
        page = update(lab, "label", word=name, key=key, answer=y)
    return page


def test_invariance_and_unsupported_shapes():
    assert shape(["左", "右", "左"]) == shape([5, 6, 5]) == "ABA"
    assert shape([(0, 2), (0, 3), (0, 2), (4, 1)]) == "ABAC"
    assert len(SHAPES) == 277 and len(catalogue()) == 594
    assert len(list(scenes(1))) == 1215 and len(pool()) == 164
    assert len({rule.true for rule in catalogue()}) == 594
    assert all(q.key == k and shape(q.masks) == k for k, q in pool().items())
    for x in ([1, 2], [1, 1, 3], list(range(8))):
        with pytest.raises(ValueError):
            shape(x)
    for pairs in ([("ABC", 1)], [("AAC", False)], [("ABA", False), ("ABA", True)]):
        with pytest.raises(ValueError):
            Review.fit(pairs)


def test_no_guess_on_a_single_sign_or_disagreement(local):
    v = Concept("詞")
    assert v.ask().key == "ABA"
    v = v.revise("ABA", True, "manual", 1)
    assert "正反例" in check(v, "ABA")
    assert not PatternBook((v,)).intent(Goal(v.word)).ready
    item = lesson(local, "折返")
    assert item.theory().count == 1 and item.review().near.count == 2
    assert not item.ask() and all(m.key in pool() for m in item.labels)
    different = [k for k in SHAPES if item.review().near.read(k) is None]
    assert different and "不同解釋" in check(item, different[0])
    assert local.mind.patterns.intent(Goal("折返")).judge(different[0]) is None


def test_all_single_corruptions_in_examples():
    for w, t in COURSES.items():
        for flip in range(0, LIMIT + 1):
            v = Concept(w)
            while q := v.ask():
                v = v.revise(
                    q.key,
                    example(t, pool()[q.key]) ^ (len(v.labels) + 1 == flip),
                    "manual",
                    len(v.labels) + 1,
                )
            review = v.review()
            assert review.near.count > 0
            for key in SHAPES:
                guess = review.near.read(key)
                if guess is not None:
                    truth = example(t, SimpleNamespace(masks=tuple(key)))
                    assert truth == guess
            wrong = v.conflicts()
            if wrong:
                assert v.labels[flip - 1].key in wrong
                assert v.labels[flip - 1].key in v.alternatives()
                subset = [(x.key, x.yes) for x in v.labels if x.key in wrong]
                assert not Meaning.fit(subset).count
                for row in subset:
                    assert Meaning.fit(x for x in subset if x != row).count


def test_conflict_cannot_trigger_action_until_teacher_intervenes(local):
    p = manual(local, wrong=(3,))
    assert not p["focus"]["possible"] and not p["focus"]["ready"]
    assert p["examples"][2]["restore"] and p["examples"][2]["conflict"]
    assert "暫停試走" in answer(local, "環", "ABA")
    old = local.owner.current
    with pytest.raises(ValueError):
        try_goal(local, Goal("環"), "auto")
    assert old is local.owner.current
    row = p["examples"][2]
    now = update(local, "revise", word="環", key=row["key"], answer=not row["answer"])
    assert now["focus"]["ready"] and now["focus"]["possible"]
    assert now["examples"][-1]["answer"] != row["answer"]
    assert not now["focus"]["machine"]
    assert try_goal(local, Goal("環"), "track")["kind"] == "travel"
    assert Mind.recover(local.owner).patterns == local.mind.patterns


def test_reject_stale_or_forged_lesson(local):
    open_page = update(local, "open")
    k = open_page["question"]["key"]
    p = update(local, "label", word="歸巢", key=k, answer=True)
    assert not p["focus"]["machine"]
    before = local.owner.current
    for request in [
        dict(op="label", word="歸巢", key=k, answer=False),
        dict(op="revise", word="歸巢", key=k, answer=True),
        dict(op="revise", word="歸巢", key=k, answer=False, sha256=open_page["sha256"]),
        dict(op="label", word="a", key=k, answer=1),
        dict(op="example", word="歸巢"),
        dict(op="read", word="名字/", extra=True),
        dict(op="read", word=""),
        dict(op="read", word="A" * 13),
        dict(op="label", word="題", key="ABC", answer=True),
        dict(op="forget", word="歸巢", confirmation=""),
        dict(op="travel", word="歸巢", second="", negate=False, avoid=None, copy=0, world="auto"),
    ]:
        with pytest.raises(ValueError):
            update(local, **request)
        assert local.owner.current is before
    for i in range(1, WORDS):
        update(local, "label", word=f"詞{i}", key=k, answer=False)
    with pytest.raises(ValueError):
        update(local, "label", word="超過", key=k, answer=False)
    assert len(local.mind.patterns.words) == WORDS
    update(local, "revise", word="歸巢", key=k, answer=None)
    assert len(local.mind.patterns.words) == WORDS - 1


def test_echo_is_not_a_command(local):
    for w in ("歸巢", "折返", "初訪"):
        lesson(local, w)
    assert try_goal(local, Goal("歸巢", "初訪"), "gear")["kind"] == "incompatible"
    assert not local.mind.models
    assert try_goal(local, Goal("歸巢", "折返", True), "gear")["kind"] == "travel"
    old = local.owner.current
    assert "實際走過" in reply(local, "順序 歸巢 在哪裡試過")["text"]
    assert "找不到" in reply(local, "順序 歸巢 加上初訪")["text"]
    for s in (
        "第1筆",
        "拿掉第1筆呢",
        "能走嗎",
        "加上折返",
        "但不折返",
        "我的觀測",
        "ABA",
        "ABC",
        "會哪些詞",
        "AAB",
        "試走一次",
    ):
        result = reply(local, "順序 歸巢 " + s)
        assert result["sha256"] == old.digest and not result["physical_authority"]
        assert not result["keys"] and result["text"]
    assert local.owner.current is old
    recovered = Lab(local.owner, 200)
    assert not recovered.mind.ready("gear") and recovered.mind.trial_budget == 0
    assert "尚未驗證" in answer(recovered, "歸巢", "能走嗎")
    assert "分段傳動" in answer(recovered, "歸巢", "在哪裡試過")


def test_recall_survives_superseded_episodes_and_correction(local):
    lesson(local, "歸巢")
    lesson(local, "折返")
    for i in range(22):
        goal = Goal("歸巢") if i % 2 else Goal("折返")
        val = try_goal(local, goal, "track", fit=True)
        assert val["kind"] == "travel"
        assert Mind.recover(local.owner).patterns == local.mind.patterns
    book = local.mind.patterns
    assert len(book.trials) == 12 and len(book.older) == 2
    assert sum(a.attempts for a in book.totals().values()) == 22
    key = book.get("歸巢").labels[0].key
    page = update(local, "revise", word="歸巢", key=key, answer=None)
    assert page["attempts"] == 11 and page["event"]["removed"] == 6
    assert all(t.goal.word == "折返" for t in local.mind.patterns.trials)
    update(local, "forget", word="折返", confirmation="折返")
    assert not Mind.recover(local.owner).patterns.totals()
    update(local, "forget", word="歸巢", confirmation="歸巢")
    assert "patterns" not in json.loads(local.owner.current.data)


def test_disagreement_at_the_first_step_stops_without_spending_the_rest(local):
    lesson(local, "歸巢")
    first = try_goal(local, Goal("歸巢"), "track")
    assert first["kind"] == "travel"
    before = local.mind.clock
    local.worlds["track"].reverse = True
    second = try_goal(local, Goal("歸巢"), "track")
    assert second["kind"] == "mismatch" and second["steps"] == 0
    assert local.mind.clock == before + 1 and local.mind.trial_budget == 0
    assert not local.mind.ready("track")
    assert "已停止" in answer(local, "歸巢", "上次呢")
    assert len(Mind.recover(local.owner).patterns.trials[-1].seen) == 2
    third = try_goal(local, Goal("歸巢"), "track")
    assert third["kind"] == "travel" and third["steps"]


@pytest.mark.parametrize("world", list(NAMES))
def test_path_obeys_start_obstacle_budget_and_history(local, world):
    lesson(local, "歸巢")
    intent = local.mind.patterns.intent(Goal("歸巢"))
    model = Model(5)
    plant = Plant(world, 200)
    tick = 0
    for _ in range(2):
        for p in itertools.product(range(5), repeat=2):
            for k in range(4):
                tick += 1
                model.ingest(p, k, plant.transition(p, k), tick)
    model.consolidate()
    start = (2, 2)
    none = search(model, start, intent, avoid=start)
    assert not none.result and not none.probes
    assert not search(model, start, intent, limit=1).result
    assert not search(model, start, intent, required="ABC").result
    route = search(model, start, intent, required="ABCBA", avoid=(2, 3)).result
    assert route.key == "ABCBA" and (2, 3) not in route.path
    x = start
    for k, y in zip(route.keys, route.path[1:], strict=True):
        x = plant.transition(x, k)
        assert x == y
    previous = search(model, start, intent).result.key
    assert search(model, start, intent, done=frozenset([previous])).result.key != previous


def test_latest_signal_transfers_the_order_without_modifying_the_signal(local):
    # Four ten-second segments end in torso, arm, torso.
    for start in range(0, 1000, 125):
        lines = b"".join(packet(sample(i)) for i in range(start, start + 125)).decode()
        local.apply(
            dict(
                action="samples",
                op="input",
                scale="raw",
                start=start == 0,
                lines=lines,
                sha256=local.owner.current.digest,
            )
        )
    old = local.mind.senses
    lesson(local, "歸巢")
    data = update(local, "read", word="歸巢")
    assert data["personal"][0]["key"] == "ABA" and data["personal"][0]["matches"]
    assert "ABA 符合" in answer(local, "歸巢", "我的觀測")
    with pytest.raises(ValueError):
        try_goal(local, Goal("歸巢"), "gear", copy=7)
    result = try_goal(local, Goal("歸巢"), "gear", copy=3)
    assert result["key"] == "ABA" and result["kind"] == "travel"
    assert local.mind.senses is old
    assert Mind.recover(local.owner).senses.pack() == old.pack()
    assert "personal" not in json.loads(local.owner.current.data)["patterns"]


def test_tampered_automatic_lesson_trial_and_order_are_rejected(local):
    lesson(local, "歸巢")
    try_goal(local, Goal("歸巢"), "track")
    r = local.owner.current
    for change in ("answer", "origin", "repeat", "order", "winner", "token", "source", "episode"):
        data = json.loads(r.data)
        book = data["patterns"]
        first = book["words"][0][1][0]
        trial = book["trials"][-1]
        if change == "answer":
            first[2] = not first[2]
        if change == "origin":
            book["bank"] = "x" * 64
        if change == "repeat":
            book["words"].append(book["words"][0])
        if change == "order":
            first[0] = r.tick + 1
        if change == "winner":
            trial[5][1] = [5, 5]
        if change == "token":
            trial[3][0] = True
        if change == "source":
            trial[6] = ""
        if change == "episode":
            trial[3][0] = (trial[3][0] + 1) % 4
        altered = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        with pytest.raises(ValueError):
            Mind.recover(SimpleNamespace(current=replace(r, data=altered)))


def test_automatic_course_is_bounded_and_yields_composed_trials(local):
    for _ in range(81):
        event = advance(local)
        assert event["kind"] in ("travel", "example")
    info = update(local, "open")
    assert info["lessons"] == 70 and info["resolved"] == 4
    assert info["completed"] == info["attempts"] == 11
    assert any(t.goal.second for t in local.mind.patterns.trials)
    assert set(t.world for t in local.mind.patterns.trials) == set(NAMES)


def test_cli_refuses_to_finish_a_manual_course(tmp_path, monkeypatch, capsys):
    root = tmp_path / "p"
    initialize(root)
    with journal(root) as writer:
        manual(Lab(writer, 200), name="歸巢")
        old = writer.current
    monkeypatch.setattr("sys.argv", ["tfcd-roam", "--store", str(root), "--learn", "歸巢"])
    with pytest.raises(SystemExit):
        roam.main()
    assert "manual labels" in capsys.readouterr().err
    with journal(root) as writer:
        assert writer.current == old
