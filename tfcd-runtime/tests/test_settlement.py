"""The forager can only update from verified, durable, simulated visits."""

import json
import sys

import pytest

from tfcd.continuity import PaidWindow
from tfcd.intervention import Interventions
from tfcd.journal import Journal, initialize, journal
from tfcd.lab import Lab, main
from tfcd.notices import Notices, Vote
from tfcd.response import Listener
from tfcd.settlement import advance
from tfcd.worlds import Plant


@pytest.fixture()
def store(tmp_path, monkeypatch):
    def fixed(self, base, ceiling, *, seed=200, null_windows=False):
        self.base, self.ceiling, self.last = base, ceiling, base
        self.used = self.suppressed = 0
        self.gate = Interventions(seed, spent=base, null_windows=null_windows, randomize=False)

    monkeypatch.setattr(PaidWindow, "__init__", fixed)
    root = tmp_path / "local"
    initialize(root)
    return root


def ask(lab, op, **data):
    if op != "open":
        data.setdefault("sha256", lab.owner.current.digest)
    d = lab.apply(dict(action="habitat", op=op, **data))
    assert d["physical_authority"] is False and d["sha256"] == lab.owner.current.digest
    return d


def test_persistent_forager_uses_both_memory_and_current_input(store):
    seed = 200
    count = 0
    initial = last = None
    for end in [37, 85, 129, 160]:
        with journal(store) as owner:
            lab = Lab(owner, seed)
            view = ask(lab, "open")
            assert lab.mind.trial_budget == 0 and lab.mind.live is None and lab.token is None
            assert view["turn"] == count
            if count:
                assert view["sha256"] == last["sha256"] and view["recent"] == last["recent"]
            else:
                initial = view["sha256"]
                assert "自主棲地" in lab.reply("棲地記憶")["text"]
            while count < end:
                last = ask(lab, "advance")
                assert last["event"] in ("fed", "rest")
                if last["event"] == "fed":
                    count += 1
                    receipt = last["last"]
                    assert receipt["turn"] == count and 1 <= len(receipt["keys"]) <= 8
                    assert sum(receipt["votes"]) == receipt["forecast"]
                assert last["turn"] == count
                assert (
                    last["level"]
                    == 32 + last["gained"] + 4 * last["rests"] - last["spent"] - last["spill"]
                )
            assert len(last["recent"]) == 12
            assert lab.reply("棲地狀態")["text"].startswith(f"完成 {end} 次")
            report = lab.reply(f"棲地回想 {end - 11}")
            assert report["text"].startswith(f"第 {end - 11} 次") and not report["physical_authority"]
            assert "找不到" in lab.reply(f"棲地為什麼 {end - 12}")["text"]
            response = lab.reply("棲地比較 目前 電路 1 2")["text"]
            assert "種相容寫法" in response or "先不選" in response
            assert "請確認" in lab.reply("棲地比較 目前 電路 1 1")["text"]
            assert "請確認" in lab.reply("棲地比較 目前 電路 9 9999")["text"]
            assert "找不到" in lab.reply("棲地比較 999 電路 1 2")["text"]
            assert "回饋" in lab.reply("棲地記憶")["text"]
            recalled = ask(lab, "recall", turn=end - 10)
            assert recalled["selected"]["turn"] == end - 10
            assert recalled["sha256"] == last["sha256"]
            with pytest.raises(ValueError):
                ask(lab, "advance", sha256=initial)
            with pytest.raises(ValueError):
                ask(lab, "recall", turn=end - 12)
            assert owner.current.digest == last["sha256"]
    assert last["records"] and last["changes"] >= 2 and last["recalls"]
    with journal(store) as owner:
        lab = Lab(owner, seed)
        assert lab.mind.camp.turn == 160 and owner.current.data == lab.mind.pack()
        assert lab.mind.camp.preference.memories
        assert lab.mind.live is None and lab.mind.trial_budget == 0


def test_change_does_not_give_a_hint_and_posthoc_words_cannot_change_choice(store):
    with journal(store) as owner:
        lab = Lab(owner, 201)
        one = ask(lab, "advance")
        original = lab.mind.camp
        before = one["sha256"]
        lab.token = "unused"
        result = ask(lab, "change")
        assert result["turn"] == 1 and result["last"] == one["last"]
        assert lab.mind.camp.preference == original.preference and lab.mind.camp.shift == 1
        assert result["sha256"] != before and not lab.token
        for params in [
            dict(op="advance", side=1),
            dict(op="change", shift=3),
            dict(op="recall", turn=True),
            dict(op="relate", turn=1, word=[]),
            dict(op="advance", physical_authority=True),
        ]:
            with pytest.raises(ValueError):
                ask(lab, **params)
        pair = original.visits[-1].pair
        lab.mind.comparisons = lab.mind.comparisons.learn("起伏", pair, 1)
        second = ask(lab, "advance")
        assert second["words"] == ["起伏"]
        post = ask(lab, "relate", word="起伏", turn=1)
        assert post["selected"] == one["last"] and "事後比較" in post["text"]
        assert post["sha256"] == second["sha256"]
    with journal(store) as owner:
        lab = Lab(owner, 201)
        assert ask(lab, "open")["words"] == ["起伏"]
        assert lab.mind.camp.shift == 1


def test_unexpected_motion_immediately_invalidates_route_and_earns_nothing(store):
    with journal(store) as owner:
        lab = Lab(owner, 200)
        ask(lab, "advance")
        before = lab.mind.camp
        assert lab.mind.trial_budget >= 8
        start = lab.mind.clock
        lab.worlds["track"] = Plant("track", 200, reverse=True)
        assert advance(lab)["event"] == "mismatch"
        assert lab.mind.clock == start + 1 and lab.mind.camp == before
        assert lab.mind.trial_budget == 0 and lab.mind.live is None and lab.token is None
        assert lab.mind.clock == owner.current.tick
    with journal(store) as owner:
        assert Lab(owner, 200).mind.camp == before


def test_aborted_publish_cannot_answer_or_advance_from_unconfirmed_visit(store, monkeypatch):
    with journal(store) as owner:
        lab = Lab(owner, 207)
        lab.train("track")
        prior = owner.current.digest

        def reject(*a, **kw):
            raise OSError("simulated disk failure")

        with monkeypatch.context() as patch:
            patch.setattr(Journal, "publish", reject)
            with pytest.raises(OSError):
                ask(lab, "advance")
        assert owner.current.digest == prior and lab.revoked
        for cmd in ("advance", "open", "change"):
            with pytest.raises(RuntimeError):
                ask(lab, cmd)
        with pytest.raises(RuntimeError):
            lab.reply("棲地")
    with journal(store) as owner:
        assert Lab(owner, 207).mind.camp is None


def test_four_confirmed_observations_can_recall_one_grounded_action_without_granting_a_second(store):
    with journal(store) as owner:
        lab = Lab(owner, 200)
        lab.train("track")
        cue = lab.reply("如果 右 上")
        assert lab.walk(cue["trial"], "斜飛")["kind"] == "walk"
        listener = Listener(lab, 1, choose=False)
        guard = Notices("cautious")
        sensor = "f" * 64
        for index in range(1, 12):
            raw = Vote(index, index * 10**9, sensor, "斜飛", 2, "斜飛")
            result = guard.apply(raw.message(), listener)
            if index == 4:
                assert result["response"]["status"] == "performed"
                assert not result["response"]["physical_authority"]
            else:
                assert "response" not in result
        assert listener.remaining == 0 and len(lab.mind.responses) == 1
        assert tuple(lab.mind.responses[-1][:3]) == ("斜飛", sensor, 4)
        guard.apply(dict(event="gap"), listener)
        for index in range(12, 16):
            raw = Vote(index, (index + 30) * 10**9, sensor, "斜飛", 2, "斜飛")
            result = guard.apply(raw.message(), listener)
        assert result["response"]["status"] == "limit"
        assert len(lab.mind.responses) == 1


def test_cli_feedback_and_request_bounds(store, monkeypatch, capsys):
    prefix = ["tfcd-lab", "--store", str(store), "--forage"]
    monkeypatch.setattr(sys, "argv", [*prefix, "4", "--ask", "棲地狀態"])
    assert main() == 0
    rows = [json.loads(row) for row in capsys.readouterr().out.splitlines()]
    assert len(rows) == 5 and rows[-1]["text"].startswith("完成 4 次")
    assert all(r["physical_authority"] is False for r in rows)
    for option in ["0", "-1", "4097"]:
        monkeypatch.setattr(sys, "argv", [*prefix, option])
        with pytest.raises(SystemExit):
            main()
