from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product

import pytest

from tfcd import recall
from tfcd.experience import Experience
from tfcd.intervals import Event, changes
from tfcd.itinerary import follow, plan
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.living import Life
from tfcd.patterns import shape
from tfcd.play import Goal, Map
from tfcd.play_space import Device
from tfcd.recall import Index, observed
from tfcd.utter_cli import teach


def ask(lab, op, **fields):
    return lab.apply(dict(action="recall", op=op, sha256=lab.owner.current.digest, **fields))


def query(lab, text="交替三次", room="dial", avoid=None):
    return ask(lab, "find", text=text, room=room, avoid=avoid)


def life(lab, op, **fields):
    return lab.apply(dict(action="life", op=op, sha256=lab.owner.current.digest, **fields))


def start(lab):
    life(lab, "run", steps=7)
    life(lab, "remember", word="交替", rule="ABABAB")
    teach(lab, 14)


@pytest.fixture
def lab(tmp_path):
    p = tmp_path / "book"
    initialize(p)
    with journal(p) as f:
        actor = Lab(f, 200)
        start(actor)
        yield actor


def test_finds_only_visible_observations_across_restart(lab):
    r = lab.owner.current
    assert lab.reply("回想 交替兩次")["kind"] == "abstain"
    assert "研習 回想" in lab.reply("研習 回想")["text"]
    a = lab.reply("研習 回想 交替兩次")["recall"]
    assert a["words"] == ["交替", "交替"]
    assert a["patterns"][0]["witness"] == ["飛魚兩次", "流星兩次"]
    assert a["traces"][0]["last"] == {"start": 744, "end": 798, "values": (7, 3) * 5 + (7,)}
    assert lab.owner.current == r and lab.mind.pack() == r.data
    assert Lab(lab.owner, 200).reply("研習回想 交替兩次")["recall"] == a
    b = query(lab, "交替三次")
    assert "token" in b and b["recall"]["traces"][0]["total"] == 0
    assert b["recall"]["simulation"]["cost"] == 15
    assert lab.owner.current == r
    obj = ask(lab, "accept", token=b["token"])
    assert obj["done"] and len(obj["records"]) == 2
    assert obj["records"][1]["begin"] == 0 and obj["observed"] == (3, 5) * 8
    assert lab.owner.current.generation == r.generation + 1
    assert lab.mind.living.spent == 10
    assert lab.mind.living.credit == 14
    assert Mind.recover(lab.owner).pack() == lab.mind.pack()
    assert query(lab)["recall"]["traces"][0]["total"] == 0


def test_withdrawal_hypothesis_and_cancel(lab):
    original = lab.owner.current
    preview = query(lab, "交替兩次")
    saved = preview["recall"]["patterns"][0]["demonstrations"][0]
    cut = ask(lab, "without", text="交替兩次", room="dial", avoid=None, tick=saved["tick"])
    assert cut["hypothetical"] and "token" not in cut and "words" not in cut["recall"]
    with pytest.raises(ValueError):
        ask(lab, "accept", token=preview["token"])
    again = query(lab, "交替兩次")
    assert preview["recall"] == again["recall"]
    ask(lab, "cancel", token=again["token"])
    with pytest.raises(ValueError):
        ask(lab, "accept", token=again["token"])
    assert lab.owner.current == original
    p = query(lab)
    life(lab, "forget", word="交替")
    with pytest.raises(ValueError):
        ask(lab, "accept", token=p["token"])
    assert "token" not in query(lab)
    life(lab, "remember", word="飛魚", rule="ABABAB")
    assert query(lab, "飛魚")["recall"]["status"] == "collision"
    life(lab, "forget", word="飛魚")
    life(lab, "remember", word="霧", rule="ABABAB")
    assert "token" in query(lab, "霧三次")


def test_single_use_plan_and_changed_keys(lab):
    token = query(lab)["token"]
    req = dict(action="recall", op="accept", token=token, sha256=lab.owner.current.digest)

    def accept(_):
        try:
            return lab.apply(req)["done"]
        except ValueError:
            return False

    with ThreadPoolExecutor(2) as pool:
        outcomes = list(pool.map(accept, range(2)))
    assert sorted(outcomes) == [False, True]
    life(lab, "shift", room="dial")
    token = query(lab)["token"]
    result = ask(lab, "accept", token=token)
    assert not result["done"] and len(result["records"]) == 1
    assert len(result["observed"]) == 2
    assert result["records"][0]["decision"] == "changed"
    assert Mind.recover(lab.owner).living.rooms["dial"].graph.known == 1
    assert "token" not in query(lab)


@pytest.mark.parametrize("position", range(1, 16))
def test_switch_at_any_press_including_the_join(lab, monkeypatch, position):
    planned = query(lab)
    before = lab.owner.current
    seen = []
    old = Device.press

    def shift(toy, key):
        if len(seen) + 1 == position:
            toy.switch()
        observed = old(toy, key)
        seen.append(observed)
        return observed

    monkeypatch.setattr(Device, "press", shift)
    result = ask(lab, "accept", token=planned["token"])
    assert not result["done"] and len(seen) == position
    assert len(result["records"]) == 1 + int(position > 10)
    assert result["records"][-1]["decision"] == "changed"
    assert tuple(seen) == result["observed"][1:]
    assert result["observed"][:-1] == ((3, 5) * 8)[:position]
    assert seen[-1] != ((3, 5) * 8)[position]
    assert lab.owner.current.generation == before.generation + 1
    reopened = Mind.recover(lab.owner)
    assert reopened.living.rooms["dial"].graph.known == 1
    assert reopened.living.rooms["dial"].graph.here == seen[-1]
    assert reopened.pack() == lab.mind.pack()
    assert "token" not in query(lab)


def test_plan_cannot_explore_to_satisfy_utterance(lab):
    r = lab.owner.current
    for args, status in (
        (("交替", "lights"), "unknown"),
        (("交替", "dial", 3), "impossible"),
        (("交替兩次三次",), "budget"),
    ):
        out = query(lab, *args)
        assert out["recall"]["simulation"]["status"] == status and "token" not in out
    for value in (-1, True, 8, {}, 0.0):
        with pytest.raises(ValueError):
            query(lab, avoid=value)
    with pytest.raises(ValueError):
        query(lab, room="track")
    assert lab.owner.current == r
    s = Life.read(lab.mind.living.pack())
    a = plan(s.rooms["dial"].graph, ("ABABAB",) * 3)
    with pytest.raises(ValueError):
        follow(s, "dial", a._replace(approach=1))
    assert s.pack() == lab.mind.living.pack()


def test_long_plan_cannot_greedily_choose_the_first_usable_pair():
    # Repeating the alternating clause can end at a dead end for the final distinct clause.
    m = Map(0)
    for x, k, y in ((0, 0, 1), (0, 1, 2), (1, 0, 0), (2, 0, 0), (2, 1, 3), (3, 0, 4)):
        m.cells[4 * x + k] = y
    first = m.route(Goal(("ABA", "ABAB")))
    assert first.states[-1] == 1
    # State 1 has only one known outgoing key. It cannot start ABA followed by a new C.
    result = plan(m, ("ABA", "ABAB", "ABAC"))
    assert result.path is not None
    assert result.path.states[-4:] == (2, 0, 2, 3)
    assert result.path.states[0] == 0 and result.approach == 0
    assert result.path.keys == min(keys for keys in product(range(2), repeat=8) if matches(m, keys))


def matches(m, keys):
    states = [0]
    for key in keys:
        y = m.expected(states[-1], key)
        if y is None or y == states[-1]:
            return False
        states.append(y)
    return (shape(states[:3]), shape(states[2:6]), shape(states[5:])) == ("ABA", "ABAB", "ABAC")


def test_joint_path_must_use_a_continuous_connection():
    m = Map(0)
    for x, k, y in ((0, 0, 1), (1, 0, 0), (0, 1, 2), (2, 0, 0), (2, 1, 3), (3, 0, 4), (4, 0, 3)):
        m.cells[4 * x + k] = y
    p = plan(m, ("ABA", "ABAB", "ABC", "ABA"), avoid=1)
    assert p.decision == "ready" and 1 not in p.path.states
    assert p.path.states[-3:] == (4, 3, 4)
    assert all(
        a[1].states[-1] == b[1].states[0] for a, b in zip(p.sections(), p.sections()[1:], strict=False)
    )


@pytest.mark.parametrize("where", ["partial", "file_sync", "rename", "directory_sync"])
def test_multi_clause_commit_is_atomic(tmp_path, monkeypatch, where):
    p = tmp_path / "study"
    initialize(p)
    with journal(p) as j:
        lab = Lab(j, 200)
        start(lab)
        old = j.publish
        a = query(lab)

        def stop(k):
            if k == where:
                raise OSError("interrupted")

        monkeypatch.setattr(j, "publish", lambda t, b: old(t, b, hook=stop))
        with pytest.raises(OSError):
            ask(lab, "accept", token=a["token"])
        assert lab.revoked
        with pytest.raises(RuntimeError):
            query(lab)
    with journal(p) as j:
        state = Mind.recover(j).living
        done = where in ("rename", "directory_sync")
        assert len(state.history) == (3 if done else 1)
        assert state.rooms["dial"].graph.pressed == (25 if done else 10)


def test_interrupted_motion_never_matches_through_gap():
    x = tuple(Event(2 * i + 2, i % 2, i == 5) for i in range(10))
    g = Index.build(x)
    assert g.locate(("ABA",)).total == 6
    r = g.locate(("ABA", "ABA"))
    assert (r.total, r.separate) == (2, 2)
    assert list(g.instances(("ABAB",) * 2)) == []
    with pytest.raises(ValueError):
        Index.build([Event(1, 3, True), Event(2, 3, False)])


def test_a_renewed_binding_is_local_to_the_clause():
    path = (1, 2, 1, 3, 2, 3, 0, 1, 0)
    idx = Index.build(Event(3 * i + 1, n, not i) for i, n in enumerate(path))
    assert idx.locate(("ABA", "ABC", "ABC", "ABA")).total == 1
    assert idx.locate(("ABA", "ABC", "ABA", "ABA")).total == 0


def test_cache_keeps_the_boundary_and_never_returns_a_future_state(monkeypatch):
    monkeypatch.setattr(recall, "BLOCK", 7)
    recall._page.cache_clear()
    try:
        x = Experience("movement")
        for n in (501, 14, 46, 120, 0, 7, 8, 21, 23, 180, 243):
            assert tuple(observed(replace(x, cursor=n))) == tuple(changes(recall.tape("movement")[:n]))
    finally:
        recall._page.cache_clear()


def test_private_recall_respects_retention_and_does_not_reopen_public_files(monkeypatch):
    s = Life.create(live=True)
    for i in range(80):
        s.listen((i // 2) % 2 | (16 if i == 74 else 0), i + 1)

    def never(_):
        raise AssertionError("opened a public tape")

    monkeypatch.setattr(recall, "tape", never)
    index = Index.build(observed(s.study))
    assert len(index.events) == 16 and index.events[-3].first
    assert index.locate(("ABA",)).total == 12
