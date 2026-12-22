import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest

from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.utter_cli import interact, send, teach
from tfcd.utter_room import CONFIRM
from tfcd.utter_tutor import TARGET, prompts
from tfcd.utterance import RECENT, Page, Workbook
from tfcd.worlds import Plant


@pytest.fixture
def lab(tmp_path):
    p = tmp_path / "study"
    initialize(p)
    with journal(p) as owner:
        yield Lab(owner, 200)


def test_instructed_only_after_confirmed_history(lab):
    assert TARGET not in prompts()
    virgin = lab.owner.current
    assert not send(lab, "read", text=TARGET)["meaning"]["can_plan"]
    assert not lab.reply("句意 " + TARGET)["keys"]
    assert interact(lab, "track", TARGET)["status"] == "read"
    assert lab.owner.current == virgin
    assert len(teach(lab, 10)["demonstrations"]) == 10
    split = send(lab, "read", text=TARGET)["meaning"]
    assert set(split["alternatives"]) == {"右上上", "右上右上"} and not split["moves"]
    old = lab.owner.current
    with pytest.raises(ValueError):
        send(lab, "plan", text=TARGET)
    assert lab.owner.current == old
    v = teach(lab, 4)
    assert len(v["book"]["lessons"]) == 14 and v["book"]["budget"] == 0
    y = send(lab, "read", text=TARGET)["meaning"]
    assert (
        y["moves"] == "右上上" and y["status"] == "derived" and y["tree"]["parts"][1]["moves"] == "上上"
    )
    tick = v["book"]["lessons"][0]["tick"]
    old = lab.owner.current
    assert not send(lab, "minus", text=TARGET, tick=tick)["meaning"]["can_plan"]
    assert lab.owner.current == old
    result = interact(lab, "gear", TARGET)
    row = result["record"]
    assert row["world"] == "gear" and row["observed"] == "右上上" and row["source"] == "trial"
    assert not result["physical_authority"] and len(result["book"]["lessons"]) == 14
    assert not result["book"]["personal"]
    reopened = Lab(lab.owner, 200)
    assert send(reopened, "read", text=TARGET)["meaning"] == y
    assert reopened.mind.trial_budget == 0 and not reopened.mind.ready("gear")
    assert reopened.mind.pack() == lab.owner.current.data


def test_no_effect_after_change_or_replayed_plan(lab):
    send(lab, "explore", world="track")
    ask = send(lab, "show", text="初晴", goals="上左下")
    assert not ask["book"]["lessons"]
    stale = ask["preview"]["token"]
    with pytest.raises(ValueError):
        send(lab, "accept", token=stale, keys=[0])
    with pytest.raises(ValueError):
        send(lab, "accept", token=stale)
    old = lab.owner.current
    token = send(lab, "show", text="初晴", goals="上左下")["preview"]["token"]
    lab.worlds["track"] = Plant("track", 200, reverse=True)
    answer = send(lab, "accept", token=token)
    assert lab.owner.current.tick == old.tick + 1
    assert answer["status"] == "miss" and answer["record"]["observed"] == "下"
    assert not answer["book"]["lessons"] and not answer["book"]["ready"]
    assert Mind.recover(lab.owner).writing == lab.mind.writing
    with pytest.raises(ValueError):
        send(lab, "accept", token=token, sha256=old.digest)


def test_competing_approvals(lab):
    send(lab, "explore", world="track")
    p = send(lab, "show", text="小雨", goals="左")

    def accept(_):
        try:
            return send(lab, "accept", token=p["preview"]["token"], sha256=p["sha256"])["status"]
        except ValueError:
            return "stale"

    with ThreadPoolExecutor(3) as pool:
        states = list(pool.map(accept, range(5)))
    assert states.count("confirmed") == 1 and states.count("stale") == 4
    assert len(lab.mind.writing.lessons) == 1


def test_conflicting_demonstrations_can_be_corrected_without_rewinding_time(lab):
    first = interact(lab, "track", "初晴", "上")
    with pytest.raises(ValueError):
        interact(lab, "track", "初晴", "上")
    second = interact(lab, "track", "初晴", "下")
    assert second["book"]["conflicts"] == ["初晴"]
    assert not second["book"]["atoms"] and not second["book"]["frames"]
    assert "矛盾" in lab.reply("句意")["text"]
    assert send(lab, "read", text="初晴")["meaning"]["status"] == "conflict"
    assert send(lab, "study")["status"] == "complete"
    with pytest.raises(ValueError):
        send(lab, "plan", text="初晴")
    old = lab.owner.current
    with pytest.raises(ValueError):
        send(lab, "remove", tick=first["record"]["tick"], sha256=first["sha256"])
    send(lab, "remove", tick=first["record"]["tick"])
    assert lab.owner.current.tick > old.tick
    assert send(lab, "read", text="初晴")["meaning"]["moves"] == "下"
    assert Mind.recover(lab.owner).writing == lab.mind.writing
    with pytest.raises(ValueError):
        send(lab, "clear", confirm=True)
    send(lab, "clear", confirm=CONFIRM)
    assert "writing" not in json.loads(lab.owner.current.data)
    assert lab.mind.models["track"] and len(lab.mind.history) > 0


def test_old_memory_keeps_its_own_provenance(lab):
    send(lab, "explore", world="track")
    lab.reply("如果 右 上")
    lab.walk(lab.token, "風車")
    old = lab.mind.routines["風車"]
    row = send(lab, "reuse", text="九曲", label="風車")["record"]
    assert row["path"] == old.path and row["tick"] > old.end_tick and row["keys"] == []
    assert lab.reply("句意 九 曲？")["text"].find("右上") > 0
    assert Mind.recover(lab.owner).writing == lab.mind.writing
    with pytest.raises(ValueError):
        send(lab, "reuse", text="沒學過", label="並不存在")


def test_episode_validation_and_read_only_queries(lab):
    interact(lab, "track", "小雨", "上右")
    raw = lab.mind.writing.pack()
    prior = lab.owner.current
    for pos, value in enumerate([-1, "foo", "outer", "!", "下", [3], [[0, 0], [0, 2]], "xyz", "bad"]):
        row = deepcopy(raw[0][0])
        row[pos] = value
        with pytest.raises(ValueError):
            Page.read(row, prior.tick)
    bad = deepcopy(raw)
    bad[0][0][5][0] = (bad[0][0][5][0] + 1) % 4
    with pytest.raises(ValueError):
        Workbook.read(bad, prior.tick, lab.mind.models, lab.mind.history, {})
    for text in ("", "\n", "<script>", "a" * 33, True):
        with pytest.raises(ValueError):
            send(lab, "read", text=text)
    assert lab.owner.current == prior


def test_durability_failure_disables_writer(lab, monkeypatch):
    send(lab, "explore", world="track")
    token = send(lab, "show", text="初晴", goals="右下")["preview"]["token"]
    original = lab.mind.pack()

    def broken(*args):
        raise OSError("uncertain write")

    monkeypatch.setattr(lab.owner, "publish", broken)
    with pytest.raises(OSError):
        send(lab, "accept", token=token)
    assert lab.revoked and lab.mind.pack() == original
    with pytest.raises(RuntimeError):
        send(lab, "open")


def test_trial_capacity_and_schema_stability(lab):
    lab.apply(dict(action="life", op="advance", sha256=lab.owner.current.digest))
    assert json.loads(lab.mind.pack())["schema"] == 18
    before = lab.mind.living.pack()
    interact(lab, "track", "雲", "上")
    for _ in range(RECENT + 2):
        interact(lab, "track", "雲")
    assert lab.mind.living.pack() == before
    assert len(lab.mind.writing.recent) == RECENT and len(lab.mind.writing.lessons) == 1
    assert json.loads(lab.mind.pack())["schema"] == 19
    assert Mind.recover(lab.owner).pack() == lab.mind.pack()


def test_cli_never_trains_to_answer(tmp_path):
    path = tmp_path / "a"
    initialize(path)
    cmd = [sys.executable, "-m", "tfcd.lab", "--store", str(path), "--ask", "句意 " + TARGET]
    assert not json.loads(subprocess.check_output(cmd))["path"]
    with journal(path) as o:
        assert o.current.tick == 0 and o.current.generation == 0
    raw = subprocess.check_output(
        [sys.executable, "-m", "tfcd.utter_cli", "--store", str(path), "--study", "14"]
    )
    assert len(json.loads(raw)["demonstrations"]) == 14
    assert "右上上" in json.loads(subprocess.check_output(cmd))["text"]
