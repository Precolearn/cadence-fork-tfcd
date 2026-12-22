"""Probe closed-loop learning, replay, abstention and transfer to the actual receiver."""

import json
import math
from base64 import b64encode
from copy import deepcopy
from dataclasses import replace

import pytest

from tfcd import journey as simulator
from tfcd.door_course import LINKS
from tfcd.door_words import ALL, SIZE
from tfcd.home import Home
from tfcd.imu import HEADER
from tfcd.inlet import demo_data
from tfcd.investigation import choose
from tfcd.journal import initialize, journal
from tfcd.journey import Checkpoint, Journey, attempt, options
from tfcd.scene_book import Notebook
from tfcd.scene_cards import classroom
from tfcd.scene_room import sample, sequence
from tfcd.successor import Successor


def test_select_before_seeing_any_target():
    items = options(0)
    prompts = tuple(x.message.words for x in items)
    actor = Successor()
    choice = choose(actor, prompts)
    assert choice.pairs == math.comb(SIZE, 2)
    assert choice.position == 1 and choice.separates == choice.pairs - 30 * math.comb(96, 2)
    assert choose(actor, prompts[::-1]).separates == choice.separates
    assert actor.state.worlds == ALL and not actor.state.names
    with pytest.raises(ValueError):
        choose(actor, ())
    for link in LINKS:
        pool = tuple(pair.message.words for k in range(4) for pair in options(k))
        q = choose(actor, pool, link)
        assert q.requested
        lex, reading = actor.state.read(pool[q.position])
        assert lex.links[reading.link] == link


def test_learner_only_gets_the_reported_bit(monkeypatch):
    original = attempt(Checkpoint())
    monkeypatch.setattr(simulator, "faulty", lambda _: True)
    changed = attempt(Checkpoint())
    assert not original.review["reported"] and changed.review["reported"]
    for name in ("words", "doors", "trial", "choice", "candidates", "source"):
        assert changed.review[name] == original.review[name]
    assert original.after.model != changed.after.model
    assert original.after.totals.hits == changed.after.totals.hits == 0
    assert changed.after.totals.faults == 1
    assert changed.after.model == Successor().observe(_positive(observation=original.review))


def _positive(observation):
    from tfcd.door_words import Lesson

    item = options(0)[observation["choice"]["position"]]
    t = observation["trial"]
    return Lesson(
        item.message.words,
        tuple(k for _, k in observation["doors"]),
        t["scans"] == 3,
        tuple(t["selected"]),
        True,
    )


def test_consensus_retracts_after_an_error_and_later_reverses():
    path = Journey()
    assert path.explore("learn") == 7
    assert [path.current.model.orientation(x) for x in LINKS] == [False, True]
    for _ in range(10):
        path.explore("one")
    v = path.describe()
    assert v["past"][-1]["trial"]["outcome"] == "hit" and not v["past"][-1]["reported"]
    assert v["remaining"] == 1 and v["near"] > 0
    assert all(x["reverse"] is None for x in v["links"])
    assert path.explore("learn") == 23
    assert path.current.model.orientation(LINKS[0]) is None
    assert path.explore("learn", link=0) == 1
    assert path.current.model.orientation(LINKS[0]) is True
    assert path.explore("learn", link=0) == 0
    assert len(path.last) == 24
    assert path.last[0].before.totals.seen == 17


def test_prediction_is_not_an_observation():
    j = Journey()
    assert j.explore("forecast") == 59
    s = j.current.totals
    assert (s.used, s.correct, s.matches, s.checks) == (1, 1, 0, 0)
    assert j.explore("learn") == 5
    s = j.current.totals
    assert (s.used, s.correct, s.matches, s.checks) == (5, 5, 1, 1)
    assert j.current.model.score == 1
    for _ in range(125):
        j.explore("one")
    assert j.current.totals.correct < j.current.totals.used
    assert j.last[-1].review["source"] == "prediction"
    assert j.last[-1].review["trial"]["outcome"] == "miss"
    while j.current.totals.seen < 394:
        j.explore("one")
    assert j.current.model.score == -2 and j.last[-1].review["withheld"]
    assert j.last[-1].review["source"] != "prediction"
    assert j.explore("forecast") == 3
    assert j.current.totals.withheld == 2
    assert len(json.dumps(j.save())) < 3800


def test_replay_is_bounded_and_chunking_does_not_change_decisions():
    j = Journey()
    assert 0 == j.current.totals.seen == len(j.last)
    assert j.describe()["trial"] is None
    one = Journey()
    for _ in range(9):
        n = j.explore("learn")
        assert n <= 64
        for _ in range(n):
            one.explore("one")
        assert Journey.load(json.loads(json.dumps(j.save()))) == one == j
        assert len(j.last) == min(24, j.current.totals.seen)
        assert j.describe() == one.describe()
    resume = Journey.load(j.save())
    for link in (0, 1, None):
        assert resume.explore("learn", link=link) == j.explore("learn", link=link)
    assert resume == j


def test_invalid_history_and_untrusted_goal_rejected():
    j = Journey()
    for goal in ("anything", None, True, []):
        with pytest.raises(ValueError):
            j.explore(goal)
    for params in (
        dict(link=True),
        dict(link=-1),
        dict(link=2),
        dict(limit=True),
        dict(limit=0),
        dict(limit=65),
    ):
        with pytest.raises(ValueError):
            j.explore("learn", **params)
    assert j.current == Checkpoint()
    j.explore("forecast")
    good = j.save()
    for k in (
        None,
        [],
        True,
        {},
        dict(good, version=True),
        dict(good, goals=[]),
        dict(good, goals=[1] * 25),
        dict(good, anchor=good["end"]),
        dict(good, end=good["anchor"]),
    ):
        with pytest.raises(ValueError):
            Journey.load(k)
    for value in (3, True, -1, None):
        d = deepcopy(good)
        d["goals"][0] = value
        with pytest.raises(ValueError):
            Journey.load(d)
    for index in (0, 1, 4, 6):
        d = deepcopy(good)
        d["end"][0][index] += 1
        with pytest.raises(ValueError):
            Journey.load(d)
    with pytest.raises(ValueError):
        Journey.load({**good, "end": [good["end"][0], "ff" * 800]})
    with pytest.raises(ValueError):
        replace(j.current, model=replace(j.current.model, method="remember"))
    assert Journey.load(good) == j


@pytest.mark.parametrize(("link", "tries"), [(0, 5), (1, 7)])
@pytest.mark.parametrize(
    ("query", "first", "last", "budget"),
    [([], 24, 40, 6), ([True, True], 24, 30, 2), ([False, False], 38, 40, 2), ([False, True], 38, 30, 6)],
)
def test_learn_only_for_requested_comparisons(query, first, last, budget, link, tries):
    c = classroom()
    n = Notebook()
    req = dict(op="pursue", link=link, queries=query, example=True)
    s = sequence(n, c, "sample", sample(), req)
    assert s["changing"] and s["pursued"] and s["status"] == "ok"
    assert s["times"] == ((last, first) if link else (first, last))
    assert s["added"] == budget == n.book.lessons and s["tried"] == tries
    assert not n.points and not n.rooms
    old = n.save(c)
    loaded = Notebook.load(c, old)
    duplicate = sequence(loaded, c, "sample", sample(), req)
    assert duplicate["times"] == s["times"] and duplicate["added"] == duplicate["tried"] == 0
    assert loaded.save(c) == old
    fixed = sequence(loaded, c, "sample", sample(), dict(req, op="refine_sequence"))
    assert fixed["status"] == "unknown" and not fixed["times"] and not fixed["changing"]
    assert all(x["detail"] is None for x in fixed["parts"])


def ask(lab, state, op, **options):
    return lab.apply(
        dict(
            action="scene",
            op=op,
            version=state["version"],
            source=state["memory"]["source"],
            index=0,
            **options,
        )
    )


def test_pursuit_and_reopening_do_not_mutate_the_receiver(tmp_path):
    path = tmp_path / "root"
    initialize(path)
    with journal(path) as owner:
        lab = Home(owner, 200, path)
        token = lab.apply(
            dict(
                action="inertial",
                op="begin",
                sha256=owner.current.digest,
                format="packed",
                practice=0,
                resend=False,
            )
        )
        for i in (0, 1):
            chunk = demo_data()[i * 48 * 700 : (i + 1) * 48 * 700]
            response = lab.apply(
                dict(
                    action="inertial",
                    op="feed",
                    serial=token["serial"],
                    sha256=owner.current.digest,
                    data=b64encode(chunk if i else HEADER + chunk).decode(),
                    index=i,
                    final=i == 1,
                )
            )
        assert response["saved"] == 96
        keep = owner.current
        v = lab.apply(dict(action="scene", op="open"))
        assert v["memory"]["source"] == "live"
        for word, cell in (("海", 19), ("海", 22), ("岸", 1), ("岸", 14)):
            v = ask(lab, v, "point", word=word, cell=cell)
        request = dict(
            link=0, example=False, queries=[dict(names=["海"], big=True), dict(names=["岸"], big=False)]
        )
        old = ask(lab, v, "journey_detail", **request)
        assert not old["series"]["times"] and old["version"] == v["version"]
        result = ask(lab, v, "pursue", **request)
        s = result["series"]
        assert s["status"] == "ok" and s["times"] == (62, 38)
        assert not s["chronological"] and s["parts"][0]["detail"]["reads"] == [(19, 10), (22, 9)]
        assert result["physical_authority"] is False and result["version"] != v["version"]
        with pytest.raises(ValueError, match="stale"):
            ask(lab, v, "journey", goal="one")
        assert owner.current == keep
    with journal(path) as owner:
        lab = Home(owner, 200, path)
        reopened = lab.apply(dict(action="scene", op="open"))
        assert reopened["journey"] == result["journey"]
        assert reopened["version"] == result["version"] and owner.current == keep
        after = ask(lab, reopened, "journey_detail", **request)
        assert after["series"]["times"] == s["times"] and after["version"] == result["version"]
        assert after["series"]["added"] == after["series"]["tried"] == 0
        advanced = ask(lab, reopened, "journey", goal="forecast")
        assert advanced["journey"]["learned"] == 59 and advanced["rooms"] == reopened["rooms"]
        assert owner.current == keep


def test_conflicting_points_do_not_trigger_a_demonstration(tmp_path):
    root = tmp_path / "folder"
    initialize(root)
    with journal(root) as owner:
        lab = Home(owner, 200, root)
        v = lab.apply(dict(action="scene", op="open"))
        for params in (
            dict(goal=0),
            dict(goal=["one"]),
            dict(goal="one", extra=True),
            dict(goal="autonomous"),
        ):
            with pytest.raises(ValueError):
                ask(lab, v, "journey", **params)
        with pytest.raises(ValueError):
            ask(lab, v, "pursue", link=False, queries=[], example=True)
        assert not (root / "classroom").exists()
        request = dict(
            example=False, link=1, queries=[dict(names=["東"], big=True), dict(names=["西"], big=False)]
        )
        for word, cell in (("東", 1), ("西", 4), ("西", 22)):
            v = ask(lab, v, "point", word=word, cell=cell)
        for value in [None, 11]:
            if value is not None:
                v = ask(lab, v, "point", word="東", cell=value)
            s = ask(lab, v, "pursue", **request)
            assert s["version"] == v["version"] and not s["journey"]["past"]
            assert s["scene"]["learned"] == 0 and not s["series"]["times"]
            assert s["series"]["parts"][0]["unresolved"] == ["東"]
        assert s["memory"]["names"][0]["status"] == "conflict"
