from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest

from tfcd.correspondence import translate
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.relay import decide, enact
from tfcd.relay_book import Library
from tfcd.utter_cli import teach


@pytest.fixture
def lab(tmp_path):
    store = tmp_path / "box"
    initialize(store)
    with journal(store) as owner:
        yield Lab(owner, 200)


def send(lab, op, **rest):
    query = dict(action="relay", op=op, **rest)
    if op != "open":
        query.setdefault("sha256", lab.owner.current.digest)
    response = lab.apply(query)
    assert response["physical_authority"] is False
    return response


def start(lab):
    for op, fields in (("run", {"steps": 7}), ("remember", {"word": "交替", "rule": "ABABAB"})):
        lab.apply(dict(action="life", op=op, sha256=lab.owner.current.digest, **fields))
    teach(lab, 14)
    send(lab, "learn")
    send(lab, "begin", design="dial", seed=240)
    send(lab, "survey", limit=16)


def test_two_paths_and_single_spend(lab):
    start(lab)
    old = lab.owner.current
    active = lab.mind.living.pack()
    q = send(lab, "plan", query="交替三次", avoid=None)
    assert old == lab.owner.current and q["proposal"]["selected"] == "inferred"
    assert q["proposal"]["borrowed"] and q["proposal"]["measured"]["status"] == "unknown"
    assert q["relay"]["panel"]["known"] + q["relay"]["panel"]["extra"] == 32
    assert "token" not in send(lab, "plan", query="交替三次", avoid=4)
    with pytest.raises(ValueError):
        send(lab, "accept", token=q["token"])
    token = send(lab, "plan", query="交替三次", avoid=None)["token"]

    def submit(_):
        try:
            return send(lab, "accept", token=token, sha256=old.digest)["experiment"]["reason"]
        except ValueError:
            return "expired"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(submit, range(2))) == ["done", "expired"]
    assert lab.owner.current.generation == old.generation + 1
    restored = Mind.recover(lab.owner)
    assert restored.pack() == lab.mind.pack() and restored.living.pack() == active
    assert restored.relay.current.graph.known < 32
    assert restored.relay.current.graph.known > q["relay"]["panel"]["known"]
    second = send(lab, "open")
    assert second["relay"] == send(Lab(lab.owner, 200), "open")["relay"]
    assert "token" not in send(lab, "plan", query="交替三次接未知", avoid=None)


def test_cancel_restart_or_new_question_revokes_plan(lab):
    start(lab)

    def token():
        return send(lab, "plan", query="交替三次", avoid=None)["token"]

    p = token()
    before = lab.owner.current
    send(lab, "cancel", token=p)
    with pytest.raises(ValueError):
        send(lab, "accept", token=p)
    p = token()
    with pytest.raises(ValueError):
        send(Lab(lab.owner, 200), "accept", token=p)
    lab.reply("研習 回想 交替兩次")
    with pytest.raises(ValueError):
        send(lab, "accept", token=p)
    assert lab.owner.current == before


def test_only_new_observed_graphs_join_and_survive_restart(lab):
    send(lab, "learn")
    with pytest.raises(ValueError):
        send(lab, "learn")
    for design in ("dial", "drum", "elbow"):
        send(lab, "begin", design=design, seed=240)
        prior = lab.owner.current.digest
        send(lab, "survey", limit=16)
        with pytest.raises(ValueError):
            send(lab, "verify", sha256=prior, limit=4)
        with pytest.raises(ValueError):
            send(lab, "adopt")
        for _ in range(4):
            step = send(lab, "verify", limit=24)
            lab = Lab(lab.owner, 200)
            if step["relay"]["panel"]["known"] == 32:
                break
        assert lab.mind.relay.current.graph.known == 32
        if design == "dial":
            with pytest.raises(ValueError):
                send(lab, "adopt")
        else:
            assert step["relay"]["panel"]["available"]
            send(lab, "adopt")
    assert len(Mind.recover(lab.owner).relay.old) == 5
    with pytest.raises(ValueError):
        send(lab, "erase", words="清除")
    send(lab, "erase", words="清除換機筆記")
    assert Mind.recover(lab.owner).relay is None


def test_bad_prediction_stops_trial_and_preserves_actual_edge():
    lib = Library.initialize(110).begin("dial", 240)
    lib, _ = lib.check(16)
    g = lib.current.graph
    b = translate(lib.bank, g)
    choice = decide(b, ("ABABAB",) * 3, None)
    first = choice.borrowed[0]
    rig = lib.current.resume(lib.bank)
    count = 0

    def observed(k):
        nonlocal count
        count += 1
        v = rig.press(k)
        return (v + 1) % 8 if count == first else v

    stopped = enact(lib.bank, g, observed, choice)
    assert count == first and stopped.reason == "rejected" and not stopped.belief.count
    c = stopped.contacts[-1]
    assert c.source == "inferred" and c.surprise and g.expected(c.origin, c.key) == c.observed
    assert stopped.belief.projection() == tuple(g.cells)


def test_sample_cost_preview_and_recovery(lab):
    start(lab)
    token = send(lab, "plan", query="交替三次", avoid=None)["token"]
    old = lab.owner.current
    w = lab.mind.relay.current
    r = send(lab, "sample", size=6, limit=5)
    assert r["experiment"] == dict(reason="inconclusive", steps=[])
    assert r["sample"]["needed"] > 5 and r["sample"]["miss_one"] == "3/4"
    assert lab.owner.current == old
    with pytest.raises(ValueError):
        send(lab, "accept", token=token)
    for extra in (dict(avoid=3), dict(size=True), dict(size=7), dict(limit=0), dict(limit=25)):
        with pytest.raises(ValueError):
            send(lab, "sample", **(dict(size=6, limit=24) | extra))
    d = send(lab, "sample", size=6, limit=24)
    assert d["experiment"]["reason"] == "checked"
    assert set(d["sample"]["visited"]) == set(d["sample"]["selected"])
    assert d["sample"]["needed"] == len(d["experiment"]["steps"]) == lab.owner.current.tick - old.tick
    assert len(d["sample"]["checked"]) == d["relay"]["panel"]["known"] - w.graph.known
    with pytest.raises(ValueError):
        send(lab, "sample", size=6, limit=24, sha256=old.digest)
    assert send(Lab(lab.owner, 200), "open")["relay"] == d["relay"]


def test_reject_changing_the_facts_under_a_learned_map():
    start = Library.initialize(110).begin("tank", 240)
    after, _ = start.check(16)
    record = after.pack()
    for alter in range(5):
        raw = deepcopy(record)
        edge = raw[1][3][0]
        edge[alter] = "inferred" if alter == 2 else 6 if alter == 3 else ((edge[alter] + 1) % 8)
        with pytest.raises(ValueError):
            Library.read(raw, after.cost)
    with pytest.raises(ValueError):
        Library.read(record, after.cost - 1)
    assert Library.read(record, after.cost) == after
