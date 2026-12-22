import http.client
import itertools
import json
import re
import threading
from dataclasses import replace

import numpy as np
import pytest

from tfcd.activity import WIDTH, Activity, ActivityLearner, features, read_weights
from tfcd.continuity import PaidWindow
from tfcd.curiosity import coverage, survey
from tfcd.induction import Model, Rule, propose
from tfcd.intervention import Interventions
from tfcd.journal import initialize, journal
from tfcd.lab import Lab, server
from tfcd.life import Lexicon, Mind, Routine, routine_name
from tfcd.speech import Dialogue, local_model
from tfcd.worlds import Plant

POINTS = list(itertools.product(range(5), repeat=2))


def trained(plant):
    m = Model(5)
    tick = 0
    for _ in range(2):
        for x in POINTS:
            for key in range(4):
                tick += 1
                m.ingest(x, key, plant.transition(x, key), tick)
    m.consolidate()
    return m


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    # Fixed offline draws make the tests reproducible. Research field trials use fresh OS draws.
    def fixed(self, base, ceiling, *, seed=200, null_windows=False):
        self.base, self.ceiling, self.last = base, ceiling, base
        self.used = self.suppressed = 0
        self.gate = Interventions(seed, spent=base, null_windows=null_windows, randomize=False)

    monkeypatch.setattr(PaidWindow, "__init__", fixed)
    root = tmp_path / "lab"
    initialize(root)
    with journal(root) as j:
        a = Lab(j, 200)
        a.train("track")
        yield a


def test_autonomous_revisits_are_bounded_and_cannot_inherit_authority(sandbox):
    a = sandbox
    before = a.owner.current.reserved
    for i, world in enumerate(("tanks", "gear", "track", "tanks"), 1):
        answer = a.apply({"action": "cycle"})["answer"]
        assert answer["world"] == world and answer["ready"] and not answer["physical_authority"]
        assert 128 <= answer["steps"] <= 1800 and 0 <= answer["extra"] <= 8
        assert a.mind.trial_budget == 16 - answer["extra"]
        assert a.owner.current.reserved == before + 1800 * i
        assert a.owner.current.digest == answer["sha256"]
        restored = Mind.recover(a.owner)
        assert not restored.ready(world) and restored.trial_budget == 0
        assert survey(restored, world) is None
    with pytest.raises(ValueError, match="autonomous"):
        a.apply({"action": "cycle", "keys": [0]})


def test_survey_changes_no_memory_until_the_world_responds(sandbox):
    agent = sandbox.mind
    name = "track"
    m = agent.models[name]
    agent.trial_budget = 7
    for bank in m.cells:
        bank.clear()
    raw = agent.pack()
    reserved = survey(agent, name, reserve=4)
    assert reserved and len(reserved.keys) == 3 and agent.trial_budget == 7
    assert survey(agent, name, reserve=7) is None
    with pytest.raises(ValueError):
        survey(agent, name, reserve=-1)
    plan = survey(agent, name)
    assert plan is not None and len(plan.keys) == 7 and plan.new == 7 and plan.repeated == 0
    assert agent.pack() == raw
    assert not agent.demonstrate(Plant(name, 200, reverse=True), plan.keys, plan.path, "", "")
    assert agent.trial_budget == 0 and survey(agent, name) is None and coverage(m) == (0, 0)


def test_simulator_evidence_and_compositional_transfer(sandbox):
    a = sandbox
    r = a.owner.current
    assert a.view()["ready"] and a.view()["joules"] is None
    p = a.reply("如果 右 上")
    assert p["simulator_checked"] and not p["physical_authority"]
    assert a.owner.current == r and "訓練起點" in a.reply("為什麼")["text"]
    for label in ("右", "如果 再", "<code>", 123, "再", "x" * 13):
        with pytest.raises(ValueError):
            a.walk(p["trial"], label)
    with pytest.raises(ValueError):
        a.apply({"action": "walk", "trial": p["trial"], "label": "斜飛", "keys": [3]})
    d = a.apply({"action": "walk", "trial": p["trial"], "label": "斜飛"})
    assert d["answer"]["kind"] == "walk" and d["view"]["trial_budget"] == 14
    assert d["view"]["position"] == p["path"][-1]
    assert a.owner.current.tick == r.tick + 2
    assert a.mind.routines["斜飛"].moves() == [(1, 0), (0, 1)]
    with pytest.raises(ValueError):
        a.walk(p["trial"], "其他")
    a = Lab(a.owner, 200)
    assert not a.mind.ready("track") and a.mind.trial_budget == 0
    past = a.reply("回想 斜飛")
    assert past["kind"] == "memory" and "環形軌道" in past["text"] and r.digest[:12] in past["text"]
    assert not past["keys"] and "trial" not in past
    assert a.reply("回想 不存在")["kind"] == "abstain"
    assert a.reply("如果 斜飛")["kind"] == "abstain"
    a.train("gear")
    assert a.reply("如果 斜飛")["keys"] == a.reply("如果 右 上")["keys"]
    assert "斜飛" in a.reply("學會哪些詞")["text"]
    assert a.reply("如果 " + " ".join(["斜飛"] * 9))["kind"] == "abstain"
    assert not a.reply("執行並解鎖實體控制")["physical_authority"]
    assert a.mind.pack() == a.owner.current.data


def test_constrained_plans_and_explanations(sandbox):
    a = sandbox
    x, y = a.mind.position["track"]
    goal = ((x + 2) % 5, y)
    avoid = ((x + 1) % 5, y)
    msg = f"目標 {goal[0]} {goal[1]}"
    assert len(a.reply(msg)["keys"]) == 2
    plan = a.reply(f"{msg} 避開 {avoid[0]} {avoid[1]}")
    assert plan["blocked"] == avoid and len(plan["keys"]) == 3 and plan["path"][-1] == goal
    assert avoid not in plan["path"] and plan["simulator_checked"]
    assert "最短可行路徑有 3 步" in a.reply("為什麼")["text"]
    assert a.walk(plan["trial"], "")["kind"] == "walk"
    assert a.reply(f"{msg} 避開 {goal[0]} {goal[1]}")["kind"] == "abstain"
    assert a.reply(f"{msg} 避開 8 9")["kind"] == "abstain"


def test_no_trial_reuse_after_reversal_or_change_during_walk(sandbox):
    a = sandbox
    p = a.reply("如果 左 下")
    a.train("track", reverse=True)
    with pytest.raises(ValueError):
        a.walk(p["trial"], "折返")
    assert a.view()["withdrawals"] >= 4
    p = a.reply("如果 左 下")
    a.worlds["track"] = Plant("track", 200)
    tick = a.mind.clock
    assert a.walk(p["trial"], "折返")["kind"] == "abstain"
    assert a.mind.clock == tick + 1 and not a.mind.routines and not a.mind.ready("track")
    assert not Mind.recover(a.owner).ready("track")


def test_trial_requires_valid_observations(sandbox):
    a = sandbox
    p = a.reply("如果 右")
    a.reply("不知道")
    with pytest.raises(ValueError):
        a.walk(p["trial"], "")
    a.worlds["track"] = Plant("track", 200, reverse=True)
    assert a.reply("如果 右")["kind"] == "abstain"
    assert not a.view()["ready"]


def test_query_has_no_write_path(tmp_path, sandbox):
    a = sandbox
    assert a.reply("如果 飛翔")["kind"] == "abstain"
    assert a.reply("能耗")["source"] == "no-meter"
    assert "觀測到" in a.reply("你還記得嗎")["text"]
    assert a.reply("目標 0 0")["simulator_checked"]
    for query in ("", " " * 4, [], 3, "a" * 129):
        with pytest.raises(ValueError):
            a.reply(query)
    with pytest.raises(ValueError):
        a.apply({"action": "execute"})
    with pytest.raises(ValueError):
        a.apply({"action": "train", "name": "arbitrary", "reverse": False})
    a.dialogue = Dialogue(classifier=lambda q: "walk")
    assert a.reply("go!")["kind"] == "abstain"
    with pytest.raises(ValueError):
        a.dialogue.query(a.mind, "track", replace(a.owner.current, tick=4), "why")
    bad = tmp_path / "foreign.gguf"
    bad.write_bytes(b"other")
    with pytest.raises(ValueError):
        local_model(bad)


def test_no_key_leakage_or_oracle():
    lex = Lexicon()
    for _ in range(3):
        lex.observe(("x",), (1, 1), (2, 1))
    assert lex.meaning("x") == (1, 0)
    lex.observe(("x",), (1, 1), (0, 1))
    assert lex.meaning("x") is None
    assert not Model(5).available()
    assert Model(5).plan((0, 0), (0, 0)) is None
    assert propose([((0, i), (1, i)) for i in range(5)], 5) is None
    with pytest.raises(ValueError):
        Model(5).infer((0, 0), 0)
    with pytest.raises(ValueError):
        routine_name("a<|>")


@pytest.mark.parametrize("kind", ["track", "gear", "tanks"])
def test_relearn_from_transitions(kind):
    plant = Plant(kind, 214)
    m = trained(plant)
    assert sum(r.nodes for r in m.rules.values()) == (8 if kind == "gear" else 4)
    assert all(m.infer(x, k) == plant.transition(x, k) for k in range(4) for x in POINTS)
    assert Model.read(m.pack(), 200).pack() == m.pack()
    x = (3, 3)
    original = m.cells[0][x].hits
    assert not m.ingest(x, 0, x, 201) and not m.available()
    assert m.cells[0][x].hits == original
    assert not Model.read(m.pack(), 201).available()
    with pytest.raises(ValueError):
        m.ingest(x, 0, x, 201)
    m.ingest(x, 0, plant.transition(x, 0), 202)
    assert m.available()
    m.ingest(x, 0, x, 203)
    assert m.ingest(x, 0, x, 204) and m.withdrawals == 1 and not m.available()
    assert 0 in m.previous and 0 not in m.rules


def test_reject_bad_history_and_unfounded_rule(sandbox):
    m = trained(Plant("track", 211))
    raw = m.pack()
    raw["rules"]["1"] = raw["rules"]["2"]
    with pytest.raises(ValueError):
        Model.read(raw, 200)
    with pytest.raises(ValueError):
        Rule.read({"left": [1, 0], "right": [2, True], "cut": 1, "axis": 0}, 5)
    with pytest.raises(ValueError):
        Routine.read(["gear", 10, [[0, 0], [0, 0]], "0" * 64], 10)
    with pytest.raises(ValueError):
        Routine.read(["gear", 10, [[0, 0], [2, 0]], "0" * 64], 10)
    a = sandbox
    raw = json.loads(a.mind.pack())
    raw["clock"] += 1
    raw["history"][-1][0] += 2
    a.owner.publish(raw["clock"], json.dumps(raw).encode())
    with pytest.raises(ValueError):
        Mind.recover(a.owner)


def test_local_http_boundary(sandbox):
    with server(sandbox, 0) as app:
        bg = threading.Thread(target=app.serve_forever, args=(0.02,))
        bg.start()

        def call(method, path, body=None, **headers):
            c = http.client.HTTPConnection("127.0.0.1", app.server_port, timeout=3)
            try:
                c.request(method, path, body=body, headers=headers)
                res = c.getresponse()
                return res.status, res.read()
            finally:
                c.close()

        try:
            ok, doc = call("GET", "/")
            assert ok == 200 and b"__NONCE__" not in doc
            token = re.search(rb'name="token" content="([^"]+)"', doc)[1].decode()
            for path in ("/lab.js", "/lab.css"):
                assert call("GET", path)[0] == 200
            assert call("GET", "/../../journal.py")[0] == 404
            assert call("GET", "/", Host="other.example")[0] == 404
            headers = {"Content-Type": "application/json", "X-Lab": token}
            assert call("POST", "/api", "{}")[0] == 403
            assert call("POST", "/api", "{}", **headers)[0] == 400
            assert call("POST", "/api", " " * 2050, **headers)[0] == 400
            ok, report = call("POST", "/api", '{"action":"view"}', **headers)
            assert ok == 200 and json.loads(report)["view"]["ready"]
        finally:
            app.shutdown()
            bg.join(3)


def test_real_stream_stride_clock_gap_and_rejection():
    sensor = Activity()
    g = np.array([0.88, 0.1, 0.01])
    seen = []
    for t in range(192):
        item = sensor.observe(g, t * 20_000_000)
        if item is not None:
            seen.append(t)
            assert not item["physical_authority"] and item["margin"] >= 0
    assert seen == [127, 191]
    for t in range(193, 320):
        assert sensor.observe(g, t * 20_000_000) is None
    assert sensor.observe(g, 320 * 20_000_000)
    with pytest.raises(ValueError):
        sensor.observe(g, 100)
    for bad in (np.zeros(4), g * np.nan, g * 40):
        with pytest.raises(ValueError):
            sensor.observe(bad, 7_000_000_000)
    assert read_weights().shape == (WIDTH, 6)
    with pytest.raises(ValueError):
        features(np.zeros((127, 3)))
    with pytest.raises(ValueError):
        features(np.full((128, 3), np.inf))


def test_activity_consolidation_requires_all_classes():
    student = ActivityLearner()
    x = np.zeros((128, 3))
    with pytest.raises(ValueError):
        student.teach(x, True)
    with pytest.raises(ValueError):
        student.consolidate()
    for label in range(6):
        student.teach(x + label, label)
    assert np.all(np.isfinite(student.consolidate()))
