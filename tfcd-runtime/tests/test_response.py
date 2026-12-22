import json

import pytest

from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.response import Listener


def cue(n, word="跳躍", sig="a"):
    return dict(event="observation", agreement=word, clip=n, sha256=sig * 64)


def prepare(app):
    app.train("track")
    answer = app.reply("如果 右 上")
    assert app.walk(answer["trial"], "跳躍")["kind"] == "walk"


@pytest.mark.parametrize("physics_first", [False, True])
def test_reopen_physics_and_a_recorded_sensor_response_in_either_order(tmp_path, physics_first):
    root = tmp_path / "combined"
    initialize(root)
    with journal(root) as disk:
        app = Lab(disk, 200)
        prepare(app)

        def experiment():
            app.apply(dict(action="physics", op="next", sha256=disk.current.digest))

        if physics_first:
            experiment()
        receiver = Listener(app, 1, choose=False)
        assert receiver.feed(cue(1)) is None
        assert receiver.feed(cue(2))["moved"]
        if not physics_first:
            experiment()
        before = disk.current.data
        assert json.loads(before)["schema"] == 6
    with journal(root) as disk:
        restored = Lab(disk, 200)
        assert restored.mind.pack() == before
        assert restored.mind.physics.stage == 1
        assert "跳躍" in restored.reply("上次感應")["text"]
        assert not restored.mind.ready("track")


def test_refractory_period_and_evidence_source(tmp_path):
    root = tmp_path / "agent"
    initialize(root)
    with journal(root) as disk:
        app = Lab(disk, 200)
        prepare(app)
        listener = Listener(app, 1, choose=False)
        assert listener.feed(cue(1)) is None
        assert listener.feed(cue(3)) is None
        assert listener.feed(cue(4, sig="c")) is None
        assert listener.feed(cue(5, word=None)) is None
        assert listener.feed(cue(6)) is None
        listener.feed({"event": "gap"})
        assert listener.feed(cue(7)) is None
        listener.feed({"event": "taught"})
        assert listener.feed(cue(8)) is None
        before = disk.current
        assert listener.feed(cue(9))["moved"]
        assert disk.current.tick == before.tick + 2 and disk.current.generation == before.generation + 1
        assert listener.feed(cue(10)) is None
        listener.reset()
        assert listener.feed(cue(11)) is None
        assert listener.feed(cue(12))["status"] == "limit"
        assert listener.feed(cue(13, word="站立")) is None
        assert listener.feed(cue(14, word="站立"))["status"] == "unmapped"
    with journal(root) as disk:
        resumed = Lab(disk, 200)
        assert not resumed.mind.live
        assert "跳躍" in resumed.reply("上次感應")["text"]
        assert "第 8、9 段" in resumed.reply("上次感應")["text"]
        record = json.loads(disk.current.data)
        record["responses"][0][0] = "站立"
        record["clock"] += 1
        disk.publish(
            record["clock"],
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(),
        )
        with pytest.raises(ValueError):
            Lab(disk, 200)


def test_web_link_selects_heldback_observations_never_client_supplied_votes(tmp_path):
    root = tmp_path / "agent"
    initialize(root)
    with journal(root) as disk:
        agent = Lab(disk, 203)
        prepare(agent)
        agent.train("gear")
        request = {"action": "respond", "pair": 0, "sha256": disk.current.digest}
        with pytest.raises(ValueError):
            agent.apply({**request, "vote": "跳躍"})
        with pytest.raises(ValueError):
            agent.apply({**request, "pair": True})
        idle = agent.apply({**request, "pair": 1})["answer"]
        assert idle["status"] == "unmapped" and disk.current.digest == request["sha256"]
        done = agent.apply(request)["answer"]
        assert done["moved"] and not done["physical_authority"] and done["world"] == "gear"
        assert "跳躍" in done["text"] and len(done["executed"]) == 3
        with pytest.raises(ValueError):
            agent.apply(request)
        assert agent.mind.responses[-1][3].moves() == agent.mind.routines["跳躍"].moves()


def test_setup_finds_closest_feasible_start_and_keeps_the_budget(tmp_path):
    root = tmp_path / "agent"
    initialize(root)
    with journal(root) as disk:
        agent = Lab(disk, 202)
        prepare(agent)
        agent.train("tanks")
        challenge = agent.reply("目標 4 4")
        if challenge["keys"]:
            assert agent.walk(challenge["trial"], "")["kind"] == "walk"
        assert agent.mind.position["tanks"] == (4, 4)
        old = agent.mind.trial_budget
        assert not agent.reply("如果 跳躍")["keys"]
        strict = Listener(agent, 1, choose=False, allow_setup=True)
        strict.feed(cue(1))
        assert strict.feed(cue(2))["status"] == "unavailable"
        assert agent.mind.trial_budget == old
        prefix = Listener(agent, 1, allow_setup=True)._position("跳躍")
        assert agent.mind.position["tanks"] == (3, 3) and len(prefix) == 2
        assert agent.mind.trial_budget == old - 2
        assert agent.reply("如果 跳躍")["path"][-1] == (4, 4)
        agent.mind.trial_budget = 2
        assert not Listener(agent, 1, allow_setup=True)._position("跳躍")


def test_arm_vote_only_on_possible_wake_and_retry_after_disagreement(tmp_path):
    root = tmp_path / "lab"
    initialize(root)
    with journal(root) as disk:
        app = Lab(disk, 200)
        prepare(app)
        listener = Listener(app, 2, choose=False, require_all=True)
        first = cue(1)
        sig = first["sha256"]
        assert not listener.needs_arm(1, "跳躍", sig)
        listener.feed(first)
        assert not listener.needs_arm(2, "跳躍", "different")
        assert listener.needs_arm(2, "跳躍", sig)
        assert listener.feed(cue(2)) is None
        observations = {k: {"word": "跳躍"} for k in ("torso", "arm", "leg")}
        observations["leg"]["word"] = "跑步"
        assert listener.feed(dict(cue(3), observations=observations)) is None
        assert listener.remaining == 2 and listener.needs_arm(4, "跳躍", sig)
        observations["leg"]["word"] = "跳躍"
        assert listener.feed(dict(cue(4), observations=observations))["moved"]
        assert not listener.needs_arm(5, "跳躍", sig)
        assert listener.remaining == 1


@pytest.mark.parametrize("confirm", [False, True])
def test_two_journals_via_public_stream_cli(tmp_path, confirm):
    import subprocess
    import sys

    from tfcd.field_stream import FieldStream

    main = tmp_path / "lab"
    sensors = tmp_path / "reader"
    initialize(main)
    initialize(sensors)
    with journal(main) as owner:
        prepare(Lab(owner, 200))

    def row(i):
        return {"at_ns": i * 40000000, "torso": [0, 0, 9.8], "arm": [0, 0, 9.8], "leg": [0, 0, 9.8]}

    with journal(sensors) as owner:
        reader = FieldStream(owner, triple=True)
        for i in range(1250):
            event = reader.accept(row(i))
        reader.accept({"answer": event["question"]["token"], "word": "跳躍"})
        recorded = owner.current.digest
    frames = [row(i) for i in range(250)]
    lines = "".join(json.dumps(msg) + "\n" for msg in frames)
    task = subprocess.run(
        [
            sys.executable,
            "-m",
            "tfcd.field_stream",
            "--store",
            str(sensors),
            "--respond-in",
            str(main),
            "--triple",
            "--defer-arm",
            "--max-cycles",
            "1",
            "--allow-setup",
            *(["--confirm-all"] if confirm else []),
        ],
        input=lines,
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    messages = [json.loads(s) for s in task.stdout.splitlines()]
    assert [r["event"] for r in messages] == ["observation", "observation", "simulation"]
    assert all(r["physical_authority"] is False for r in messages)
    assert [r["feature_calls"] for r in messages[:2]] == [2, 3 if confirm else 2]
    action = messages[-1]
    assert action["status"] == "performed" and action["sensor"] == recorded
    assert action["remaining"] == 0
    with journal(main) as disk:
        agent = Lab(disk, 200)
        assert agent.reply("上次感應")["kind"] == "memory"
        assert len(agent.mind.responses) == 1
    with journal(sensors) as store:
        assert store.current.digest == recorded
