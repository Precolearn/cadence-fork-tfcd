"""Joint workroom, navigation, memory, read-only language and intervention checks."""

import copy
import json
from dataclasses import replace

import pytest

from tfcd.continuity import PaidWindow
from tfcd.intervention import Interventions
from tfcd.journal import Journal, initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.materials import inspection, review
from tfcd.recipes import ACCEPT, ALL, SLOTS
from tfcd.seasons import season
from tfcd.stations import active, step, view
from tfcd.witness import Finding, Goal, Reading
from tfcd.workrooms import room
from tfcd.workshop import LOG_SIZE, Workshop
from tfcd.worlds import Plant


@pytest.fixture()
def world(tmp_path, monkeypatch):
    def fixed(self, base, ceiling, *, seed=200, null_windows=False):
        self.base, self.ceiling, self.last = base, ceiling, base
        self.used = self.suppressed = 0
        self.gate = Interventions(seed, spent=base, null_windows=null_windows, randomize=False)

    monkeypatch.setattr(PaidWindow, "__init__", fixed)
    root = tmp_path / "lab"
    initialize(root)
    return root


def act(lab, op, **args):
    r = dict(action="workshop", op=op, **args)
    if op not in ("open", "ask"):
        r["sha256"] = lab.owner.current.digest
    return lab.apply(r)


def until(lab, predicate, n=600):
    for _ in range(n):
        if predicate(active(lab)):
            return active(lab)
        step(lab)
    raise AssertionError("did not converge")


def accurate(book, site):
    return bool(book.chart) and all(
        bool(site.sample(button.key, mask)) == bool(ACCEPT[mask] & button.choices)
        for button in book.switches.values()
        for mask in range(ALL + 1)
    )


def test_restart_inside_order(world):
    with journal(world) as writer:
        lab = Lab(writer, 200)
        blank = writer.current
        visual = act(lab, "open")["workshop"]
        assert visual["phase"] == "name" and visual["sha256"] == blank.digest
        assert not visual["physical_authority"] and writer.current == blank
        for i in range(8):
            a = act(lab, "advance")["workshop"]
            assert not a["operations"] and not a["stock"] and a["turn"] == i + 1
        work = until(lab, lambda w: w.offset > 0)
        assert work.total == 0 and work.stock and work.plan and work.attempts == 1
        assert work.page.book.chart and work.turns == work.page.questions + 1
        assert work.events[-1].path[-1] == room(200, "track").sites[work.events[-1].key]
        assert not work.page.skills
        old = writer.current
        assert old.parent.hex() == work.events[-1].receipt
        goal = work.plan[-1]
        with pytest.raises(ValueError):
            act(lab, "select", place="tanks")
        with pytest.raises(ValueError):
            act(lab, "goal", lamp=goal)
        assert writer.current == old
    with journal(world) as writer:
        fresh = Lab(writer, 200)
        assert active(fresh) == work and writer.current == old
        assert not fresh.mind.ready(work.place) and not fresh.mind.trial_budget
        first, oriented = step(fresh)
        assert first.lamp == work.plan[1] and oriented > 0
        assert writer.current.reserved == old.reserved + 1800
        done = until(fresh, lambda w: w.total > 0)
        assert done.place == "tanks" and not done.stock and not done.plan
        skill = done.pages["track"].skills[goal]
        assert skill.steps == work.plan and skill.valid(done.pages["track"].book)
        assert Mind.recover(writer).workshop == done


def test_three_worlds(world):
    with journal(world) as writer:
        lab = Lab(writer, 200)
        work = until(lab, lambda w: w.total == 30)
        assert all(
            p.completed == 10 and min(p.trips) and len(p.skills) == 8 and p.recalled == 2
            for p in work.pages.values()
        )
        assert len(work.events) == LOG_SIZE
        assert all(accurate(p.book, room(200, name, work.shifts[name])) for name, p in work.pages.items())
        assert work.pages["tanks"].transfers and work.checks == work.attempts
        assert work.distance < lab.mind.clock
        old = writer.current
        for q, segment in [
            ("學到什麼", "水庭確認 8 條規則"),
            ("如何取得微光", "可按"),
            ("微光在水庭叫什麼", "對應"),
            ("微光在聲音室叫什麼", "找不到"),
            ("如果沒有雨滴還能做雨滴嗎", "無法取得"),
            ("雨滴的依據", "觀測步號"),
            ("能耗", "焦耳"),
            ("如何取得鑽石", "找不到"),
            ("為什麼", "完成次數"),
        ]:
            reply = lab.reply("工坊 " + q + "？")
            assert segment in reply["text"] and reply["sha256"] == old.digest
            assert not reply["physical_authority"] and not reply["keys"]
            assert reply == act(lab, "ask", q=q)["answer"]
        assert lab.mind.pack() == writer.current.data and writer.current == old
        assert Mind.recover(writer).workshop == work
        act(lab, "select", place="gear")
        goal = work.pages["gear"].book.at(3).lamp
        act(lab, "goal", lamp=goal)
        used = until(lab, lambda w: w.total == 31)
        assert used.events[-1].delivered and used.events[-1].lamp == goal
        assert used.events[-1].recall and used.events[-1].place == "gear"


def test_change_no_peeking_and_local_correction(world):
    with journal(world) as writer:
        lab = Lab(writer, 200)
        w = until(lab, lambda w: w.total == 30)
        assert w.place == "track"
        old = copy.deepcopy(w.page)
        view0 = view(lab)
        plan = w.choose()
        after = act(lab, "change")["workshop"]
        assert active(lab).choose() == plan and active(lab).page == old
        assert after["sha256"] != view0["sha256"] and after["ports"] == view0["ports"]
        site = room(200, "track", 1)
        assert not accurate(old.book, site)
        change = until(lab, lambda x: x.events[-1].conflict)
        cause = change.events[-1]
        assert cause.place == "track" and cause.removed >= 1 and not change.plan
        changed = change.pages["track"]
        for i in SLOTS:
            assert changed.book.at(i).epoch == int(i == cause.lamp)
            assert (i in changed.skills) == (cause.lamp not in old.skills[i].steps)
        assert "舊解釋" in lab.reply("工坊為什麼改變")["text"]
        assert Mind.recover(writer).workshop == change
        again = until(lab, lambda x: x.pages["track"].book.chart)
        assert accurate(again.pages["track"].book, site)
        check = again.pages["track"].book
        readings = [inspection(check, k, True) for k in range(32)]
        assert {p[:2] for p in readings if not p[2]} == set(review(check.chart))
        assert all(v[2] == (i % 4 == 3) for i, v in enumerate(readings))
        for i, m, new in readings:
            if new:
                key = check.at(i).key
                assert i == cause.lamp and site.sample(key, m) != room(200, "track").sample(key, m)
        assert act(lab, "focus", enabled=True)["workshop"]["focus"]
        assert Mind.recover(writer).workshop.focus
        assert again.pages["tanks"].book.chart == w.pages["tanks"].book.chart
        renewed = until(lab, lambda x: len(x.pages["track"].skills) == 8)
        assert all(v.valid(renewed.pages["track"].book) for v in renewed.pages["track"].skills.values())
        assert Mind.recover(writer).workshop == renewed


def test_observed_motion_only(world):
    with journal(world) as writer:
        lab = Lab(writer, 200)
        w = until(lab, lambda w: w.page.book.chart is not None)
        lab.train(w.place, adaptive=True)
        assert lab.mind.ready(w.place)
        # Swap the world after the live credentials have been obtained.
        lab.worlds["track"] = Plant("track", 200, reverse=True)
        oldcheck = w.attempts
        start = lab.mind.position["track"]
        first, _ = step(lab)
        if first.kind == "make":
            # Already at the pad: reach a different one.
            assert not first.keys
            oldcheck += 1
            first, _ = step(lab)
        assert first.kind == "navigation" and len(first.keys) == 1
        assert first.path[0] == start and len(first.path) == 2
        assert first.path[1] == lab.worlds["track"].transition(start, first.keys[0])
        assert active(lab).attempts == oldcheck and not lab.mind.ready("track")
        assert "途中" in lab.reply("工坊記憶")["text"]
        assert Mind.recover(writer).workshop == active(lab)


def test_hidden_rewiring():
    for seed in range(200, 220):
        for place in ("track", "gear", "tanks"):
            old = season(seed, place, 0)
            altered = []
            for shift in range(1, 31):
                new = season(seed, place, shift)
                assert old.sites == new.sites and old.ports == new.ports and old.lamps == new.lamps
                changes = [i for i in SLOTS if old.wiring[i] != new.wiring[i]]
                assert len(changes) == 1
                altered.extend(changes)
                assert all(gate.works(ALL) for gate in new.wiring)
                old = new
            assert len(set(altered)) == 6


def test_unearned_changes(world):
    with journal(world) as writer:
        lab = Lab(writer, 200)
        blank = writer.current
        act(lab, "advance")
        present = writer.current
        for bad in [
            dict(op="advance", sha256=blank.digest),
            dict(op="advance", sha256=present.digest, keys=[0]),
            dict(op="goal", sha256=present.digest, lamp=True),
            dict(op="goal", sha256=present.digest, lamp=0),
            dict(op="select", sha256=present.digest, place="out"),
            dict(op="ask", q="問" * 97),
            dict(op="open", seed=55),
        ]:
            with pytest.raises(ValueError):
                lab.apply(dict(action="workshop", **bad))
            assert writer.current == present
        w = active(lab)
        with pytest.raises(ValueError):
            w.notice(replace(w.choose(), key=7), None, 10, present.digest)
        with pytest.raises(ValueError):
            step(lab, batch=0)
        assert lab.mind.pack() == writer.current.data


def test_corruption(world):
    with journal(world) as writer:
        lab = Lab(writer, 200)
        w = until(lab, lambda w: w.total > 0 and w.offset > 0)
        t = lab.mind.clock
        raw = w.pack()
        for key, val in (
            ("offset", 0),
            ("plan", list(w.plan[::-1])),
            ("reused", True),
            ("attempts", t),
            ("checks", False),
            ("distance", t + 1),
            ("turns", 0),
            ("events", raw["events"][:-1]),
            ("seed", -1),
            ("place", "invalid"),
        ):
            with pytest.raises(ValueError):
                Workshop.read(dict(raw, **{key: val}), t)
        for i, val in (
            (0, t + 1),
            (1, "alien"),
            (2, "review"),
            (6, False),
            (12, []),
            (15, []),
            (16, "?"),
        ):
            mutation = copy.deepcopy(raw)
            mutation["events"][-1][i] = val
            with pytest.raises(ValueError):
                Workshop.read(mutation, t)
        model = json.loads(writer.current.data)
        model["workshop"]["rooms"]["track"][1][0][2][0] += 1
        with pytest.raises(ValueError, match="skill"):
            Mind.recover(replace_current(writer, model))


def replace_current(writer, model):
    record = replace(
        writer.current,
        data=json.dumps(model, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(),
    )
    return type("Store", (), {"current": record})()


def test_no_continuation_after_failed_publish(world, monkeypatch):
    with journal(world) as writer:
        lab = Lab(writer, 200)
        step(lab)
        earlier = writer.current

        def fault(self, *args):
            raise OSError("write failed")

        monkeypatch.setattr(Journal, "publish", fault)
        with pytest.raises(OSError):
            step(lab)
        assert lab.revoked and writer.current == earlier
        with pytest.raises(RuntimeError):
            act(lab, "advance")
        with pytest.raises(RuntimeError):
            view(lab)
        assert active(Lab(writer, 200)).turns == 1


def test_certificate_shape():
    goal = Goal("tanks", 4, 1)
    proof = Finding("yes", steps=(2, 4))
    observations = (Reading(2, 0, True), Reading(4, 4, True))
    assert proof.substantiated(goal, observations)
    assert not proof.substantiated(goal, observations[1:])
    assert not proof.substantiated(goal, (observations[0], Reading(4, 12, True)))
    with pytest.raises(ValueError, match="repeated"):
        proof.substantiated(goal, (observations[0], observations[0]))
    cut = Finding("no", excluded=18)
    assert cut.needs(goal) == (Reading(1, 236, False), Reading(4, 236, False))
    assert cut.substantiated(goal, cut.needs(goal))
    assert not cut.substantiated(goal, (Reading(1, 236, False), Reading(4, 236, True)))
    for bad in (
        Finding("yes", steps=(0, 4)),
        Finding("yes", steps=(2, 2, 4)),
        Finding("no", excluded=17),
        Finding("no", excluded=3),
        Finding("unknown", steps=(1,)),
    ):
        with pytest.raises(ValueError):
            bad.needs(goal)


def test_motion_link_survives_restart_and_loses_support(world):
    with journal(world) as writer:
        lab = Lab(writer, 200)
        w = until(lab, lambda w: w.total == 30)

        def motion(op, **kwargs):
            return lab.apply(
                dict(
                    action="motion",
                    op=op,
                    person=1,
                    start=768,
                    sha256=writer.current.digest,
                    word="探身",
                    **kwargs,
                )
            )

        motion("teach", slot=2)
        goal = w.pages["track"].names.index("微光")
        result = motion("bind", place="track", goal=goal)
        link = result["links"][0]
        assert link["live"] and link["product"] == "微光"
        assert [len(row["names"]) for row in link["rows"]] == [1, 1, 0]
        lab = Lab(writer, 200)
        old = writer.current
        assert "水庭" in lab.reply("動作詞 探身")["text"]
        with pytest.raises(ValueError):
            motion("verify", place="gear")
        assert old == writer.current
        proof = motion("verify", place="tanks")["latest"]["proof"]
        assert proof["verdict"] == "yes" and proof["steps"][-1] == link["rows"][1]["names"][0]
        assert not proof["physical_authority"] and not proof["keys"]
        act(lab, "select", place="track")
        act(lab, "change")
        act(lab, "verify", q="如果沒有虹光還能做微光嗎")
        assert "暫停" in lab.reply("動作詞 探身")["text"]
        assert Mind.recover(writer).motion == lab.mind.motion
        with pytest.raises(ValueError):
            motion("verify", place="tanks")
        assert motion("unlink")["links"] == []
        assert motion("forget")["count"] == 0


def test_recheck_and_long_memory(world):
    q = "如果沒有虹光還能做微光嗎"
    with journal(world) as writer:
        lab = Lab(writer, 200)
        until(lab, lambda w: w.total == 1)
        act(lab, "select", place="track")
        before = writer.current
        answer = act(lab, "ask", q=q)
        assert (
            answer["can_verify"] and "無法取得" in answer["answer"]["text"] and before == writer.current
        )
        cost = lab.mind.trial_budget
        check = act(lab, "verify", q=q)["answer"]
        assert check["verdict"] == "no" and check["cut"] and not check["steps"]
        assert 1 <= writer.current.tick - before.tick == len(check["inputs"]) <= 8
        assert lab.mind.trial_budget == cost
        act(lab, "change")
        assert "無法取得" in act(lab, "ask", q=q)["answer"]["text"]
        before = writer.current
        state = active(lab)
        outcome = act(lab, "verify", q=q)["answer"]
        delta = len(outcome["inputs"])
        assert 1 <= delta <= 8 and outcome["verdict"] != "no"
        assert any(r["changed"] for r in outcome["inputs"])
        assert not outcome["physical_authority"] and not outcome["keys"]
        invalid = lab.reply("工坊為什麼改變")["text"]
        assert "舊解釋" in invalid and "微光" in invalid
        assert active(lab).checks == state.checks and active(lab).distance == state.distance
        assert active(lab).total == state.total and active(lab).events[-1].path == ()
        assert (
            writer.current.reserved == before.reserved
            and writer.current.generation == before.generation + delta
        )
        assert Mind.recover(writer).workshop == active(lab)
        with pytest.raises(ValueError, match="stale"):
            lab.apply(dict(action="workshop", op="verify", q=q, sha256=before.digest))
        with pytest.raises(ValueError):
            act(lab, "verify", q="幫我移動")
        until(lab, lambda w: w.page.book.chart)
        fresh = act(lab, "verify", q=q)["answer"]
        assert fresh["verdict"] == "yes" and fresh["steps"][-1] == "微光"
        assert "虹光" not in fresh["steps"] and not fresh["cut"]
        assert len(fresh["inputs"]) == len(fresh["steps"])
        for _ in range(9):
            assert act(lab, "verify", q=q)["answer"]["verdict"] == "yes"
        assert not any(e.conflict for e in active(lab).events)
    with journal(world) as writer:
        lab = Lab(writer, 200)
        record = writer.current
        proof = lab.reply("工坊為什麼改變")["text"]
        assert "反例重建" in proof and "微光" in proof and "星點" in proof
        assert writer.current == record
        assert active(lab).total == 1 and not active(lab).plan
        until(lab, lambda w: w.offset)
        intermediate = writer.current
        assert not act(lab, "ask", q=q)["can_verify"]
        with pytest.raises(ValueError):
            act(lab, "verify", q=q)
        assert intermediate == writer.current and Mind.recover(writer).workshop == active(lab)
