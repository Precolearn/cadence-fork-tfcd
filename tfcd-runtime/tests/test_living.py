import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest

from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.life_feed import Reader
from tfcd.life_room import CONFIRM, describe
from tfcd.living import Life
from tfcd.living_dialog import answer, intent
from tfcd.play import Goal


def do(lab, op, **args):
    req = dict(action="life", op=op, **args)
    if op not in ("say", "open"):
        req.setdefault("sha256", lab.owner.current.digest)
    response = lab.apply(req)
    assert not response["physical_authority"]
    json.dumps(response, allow_nan=False)
    return response


@pytest.fixture
def lab(tmp_path):
    p = tmp_path / "test"
    initialize(p)
    with journal(p) as j:
        yield Lab(j, 200)


def test_no_teacher_no_presumed_actions(lab):
    assert lab.owner.current.tick == 0
    assert not do(lab, "open")["saved"]
    assert "還沒" in lab.reply("研習 上次怎麼做")["text"]
    for op, args in (
        ("try", dict(room="dial", text="ABAB")),
        ("remember", dict(word="折返", rule="ABA")),
    ):
        with pytest.raises(ValueError):
            do(lab, op, **args)
    assert lab.owner.current.generation == 0
    state = do(lab, "run", steps=6)["life"]
    assert state["changes"] == 66 and state["plan"]["targets"] == ("ABABAB",)
    assert all(r["known"] == 0 for r in state["rooms"].values())
    later = do(lab, "advance")["life"]
    assert later["changes"] == 66 and later["spent"] == 10
    assert later["trials"][0]["decision"] == "done"
    assert later["trials"][0]["seen"][-6:] == (5, 3, 5, 3, 5, 3)
    assert later["rooms"]["dial"]["known"] == 5
    assert len(later["words"][0]["samples"]) == 4


def test_meaning_counterfactual_and_surprise(lab):
    do(lab, "run", steps=7)
    orig = lab.mind.living.study.pack()
    for bad in ("試走", "下一步", "ABAB", "A", "a/", "轉盤", "在這", "交 替", "長" * 13, 1):
        with pytest.raises(ValueError):
            do(lab, "remember", word=bad, rule="ABABAB")
    do(lab, "remember", word="交替", rule="ABABAB")
    with pytest.raises(ValueError):
        do(lab, "remember", word="重複", rule="ABABAB")
    s = lab.mind.living
    assert intent(s, "在轉盤先交替再交替避開2", "tank") == ("dial", Goal(("ABABAB",) * 2, 2))
    key = lab.owner.current
    for q in (
        "如果在轉盤先交替再交替",
        "如果在轉盤交替避開3",
        "轉盤交替",
        "執行交替",
        "交替的意思",
        "上次怎麼做",
        "最近猜錯",
        "為什麼這樣猜",
        "接下來呢",
        "猜下一個",
        "反例",
    ):
        r = do(lab, "say", room="dial", text=q)
        assert r["text"] == lab.reply("研習 " + q)["text"]
        assert lab.owner.current is key and s.pack() == Life.read(s.pack()).pack()
    assert "沒有按鍵" in answer(s, "如果在轉盤先交替再交替")
    assert "衝突" in answer(s, "如果在轉盤交替避開3")
    with pytest.raises(ValueError):
        do(lab, "try", room="dial", text="如果在轉盤先交替再交替")
    assert "交替" in answer(s, "交替在哪裡試過")
    assert "ABABAB" in answer(s, "交替的意思")
    trial = do(lab, "try", room="dial", text="先交替再交替")["life"]["trials"][0]
    assert len(trial["keys"]) == 10 and not trial["auto"]
    before = lab.mind.living.rooms["dial"].graph.pack()
    do(lab, "shift", room="dial")
    assert before == lab.mind.living.rooms["dial"].graph.pack()
    v = do(lab, "try", room="dial", text="交替")["life"]
    assert v["trials"][0]["decision"] == "changed" and len(v["trials"][0]["keys"]) == 1
    assert v["rooms"]["dial"]["known"] == v["rooms"]["dial"]["revisions"] == 1
    assert v["spent"] == 10 and lab.mind.living.study.pack() == orig
    assert "預計看到" in answer(lab.mind.living, "上次怎麼做")
    assert Mind.recover(lab.owner).pack() == lab.owner.current.data
    do(lab, "forget", word="交替")
    assert "還沒有" in answer(lab.mind.living, "交替的意思")
    assert do(lab, "try", room="dial", text="ABABAB")["life"]["trials"][0]["decision"] == "done"


def test_reopen_during_transfer(tmp_path):
    p = tmp_path / "study"
    initialize(p)
    direct = Life.create()
    for n in [6, 1, 21, 20, 29, 1, 23]:
        with journal(p) as j:
            lab = Lab(j, 200)
            assert do(lab, "open")["life"] == describe(direct)
            v = do(lab, "run", steps=n)
            assert v["steps"] == [direct.step() for _ in range(n)]
            assert v["life"] == describe(direct)
            assert lab.mind.living.pack() == direct.pack()
            assert j.current.tick == direct.clock
            if direct.clock == 78:
                assert direct.study.cursor == direct.study.ideas.total == 0
                assert direct.study.ideas.imported and not direct.study.ideas.qualified()
                assert direct.study.engine.source.rows and not direct.study.engine.local.rows
                assert direct.study.kind == "electric"
    with journal(p) as j:
        assert Mind.recover(j).living.pack() == direct.pack()


def test_one_writer_one_transition(lab):
    entry = lab.owner.current.digest

    def try_once(_):
        try:
            return do(lab, "advance", sha256=entry)["life"]["clock"]
        except ValueError:
            return 0

    with ThreadPoolExecutor(max_workers=6) as tasks:
        assert sorted(tasks.map(try_once, range(10))) == [0] * 9 + [1]
    for fields in (
        dict(steps=True),
        dict(steps=33),
        dict(steps=0),
        dict(steps=1, ignore=True),
        dict(steps=2, sha256=entry),
    ):
        with pytest.raises(ValueError):
            do(lab, "run", **fields)
    with pytest.raises(ValueError):
        do(lab, "clear", confirm=True)
    assert lab.owner.current.generation == 1 and lab.mind.living.clock == 1
    assert not do(lab, "clear", confirm=CONFIRM)["saved"]
    assert lab.owner.current.tick == 2
    assert Mind.recover(lab.owner).living is None
    assert do(lab, "advance")["life"]["clock"] == 1 and lab.owner.current.tick == 3


@pytest.mark.parametrize("where", ["partial", "written", "file_sync", "rename", "directory_sync"])
def test_interrupted_acknowledgement(tmp_path, monkeypatch, where):
    p = tmp_path / "lab"
    initialize(p)
    with journal(p) as j:
        lab = Lab(j, 200)
        do(lab, "run", steps=6)
        saved = j.publish

        def fail(name):
            if name == where:
                raise OSError("disk")

        monkeypatch.setattr(j, "publish", lambda t, b: saved(t, b, hook=fail))
        with pytest.raises(OSError):
            do(lab, "advance")
        assert lab.revoked and lab.mind.living.clock == 6
        with pytest.raises(RuntimeError):
            do(lab, "open")
    with journal(p) as j:
        lab = Lab(j, 200)
        n = 7 if where in ("rename", "directory_sync") else 6
        assert lab.mind.living.clock == n
        if n == 6:
            do(lab, "advance")
        assert lab.mind.living.spent == 10
        assert len(lab.mind.living.history) == 1


def test_forgeries(lab):
    do(lab, "run", steps=7)
    state = lab.mind.living
    for path, v in (
        (("streams", "movement", "stats", 1), 1999),
        (("streams", "movement", "history", -1, 0), 0),
        (("streams", "movement", "events", -1, 0), 0),
        (("rooms", "dial", 2), 0xFFFF),
        (("rooms", "dial", 5), 10),
        (("through",), 12),
        (("spent",), 299),
        (("history", 0, 0), 0),
        (("history", 0, 2), 800),
        (("pages", 0, 3), [0, 0, 0, 0]),
        (("pages", 0, 1), 1),
        (("clock",), 4),
        (("named", "試走"), state.pages[-1].pack()),
    ):
        doc = deepcopy(state.pack())
        item = doc
        for k in path[:-1]:
            item = item[k]
        item[path[-1]] = v
        with pytest.raises(ValueError):
            Life.read(doc)


def sample(n, y=0):
    row = {"at_ns": n * 40000000}
    for i, k in enumerate(("torso", "arm", "leg")):
        row[k] = [3 * (-1) ** n if y & (1 << i) else 0, 0, 9.8]
    return json.dumps(row).encode()


def send_second(r, begin, y):
    for i in range(begin, begin + 24):
        assert r.append(sample(i, y)) is None
    return r.append(sample(begin + 24, y))


def test_actual_live_restart_and_time_break(tmp_path):
    p = tmp_path / "signals"
    initialize(p)
    with journal(p) as j:
        r = Reader(Lab(j, 200))
        assert send_second(r, 0, 1)["segment"]
        assert send_second(r, 25, 1)["changes"] == 1
        assert send_second(r, 50, 7)["stable"] == 1
        for n in range(75, 87):
            assert r.append(sample(n, 7)) is None
        assert j.current.generation == 3
    with journal(p) as j:
        lab = Lab(j, 200)
        r = Reader(lab)
        with pytest.raises(ValueError):
            r.append(sample(74))
        out = send_second(r, 75, 7)
        assert out["changes"] == 2 and not out["segment"]
        assert out["confirmed"]["predicted"] is not None
        assert do(lab, "advance")["steps"] == ["wait"]
        assert j.current.generation == 4
        r.append(sample(100))
        r.append(sample(101))
        out = send_second(r, 110, 2)
        assert out["segment"] and out["discarded"] == 2
        assert out["stable"] is None and out["predict"] is None
        assert send_second(r, 135, 2)["confirmed"]["predicted"] is None
        assert r.append(b'{"segment":true}') is None
        assert send_second(r, 160, 2)["segment"]
        assert send_second(r, 185, 2)["confirmed"]["predicted"] is None
        assert lab.mind.living.study.stats.scored == 1
        assert lab.mind.living.through == 209 * 40000000
        assert "9.8" not in j.current.data.decode() and '"torso"' not in j.current.data.decode()
        assert Mind.recover(j).living.pack() == lab.mind.living.pack()


def test_live_learns_and_tries(lab):
    r = Reader(lab)
    trials = []
    for j in range(104):
        out = send_second(r, 25 * j, [2, 6, 1, 6, 2, 6][j // 2 % 6])
        if out["trial"]:
            trials.append(out["trial"])
        assert out["second"] == j + 1 and not out["physical_authority"]
    assert trials and all(x["auto"] for x in trials)
    assert Mind.recover(lab.owner).living.spent > 0


def test_live_rejects_incompatible_input(lab):
    r = Reader(lab)
    for raw in (
        b'{"segment":1}',
        b'{"segment":true,"segment":true}',
        b"{}",
        b'{"at_ns":0}',
        b"[]",
        b"X" * 2049,
    ):
        with pytest.raises(ValueError):
            r.append(raw)
    assert not lab.owner.current.tick
    do(lab, "advance")
    with pytest.raises(ValueError):
        Reader(lab)


def test_cli_reading_does_not_train_another_world(tmp_path):
    p = tmp_path / "trial"
    initialize(p)
    with journal(p) as j:
        lab = Lab(j, 200)
        do(lab, "run", steps=7)
        expected = j.current.digest
    old = (p / "state").read_bytes()
    results = subprocess.run(
        [
            sys.executable,
            "-m",
            "tfcd.lab",
            "--store",
            str(p),
            "--ask",
            "研習 最近的規律",
            "--ask",
            "研習 上次怎麼做",
        ],
        check=True,
        capture_output=True,
    )
    rows = [json.loads(line) for line in results.stdout.splitlines()]
    assert len(rows) == 2 and all("ABABAB" in r["text"] and r["sha256"] == expected for r in rows)
    assert old == (p / "state").read_bytes()
