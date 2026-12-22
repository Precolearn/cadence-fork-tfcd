"""The integrated policy may choose a new question. It must earn and preserve each answer."""

import itertools
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest

from tfcd import circuit_room, life_room
from tfcd.circuits import CLASSES, DOMAIN
from tfcd.continuity import PaidWindow
from tfcd.crossing import Interpreter, Trace, reachable, read
from tfcd.intake import Summary, save
from tfcd.intervention import Interventions
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.light_route import Boundary, Sequence, execute, plan
from tfcd.utter_cli import interact, send

INITIAL = ("ABABAB",) * 2
FREE = ["???", "???", None, 16]
EXAMPLE = "序023兩次"


@pytest.fixture
def lab(tmp_path, monkeypatch):
    # Keep the simulator's paid exploration reproducible, including the calibration visits.
    def fixed(self, base, ceiling, *, seed=200, null_windows=False):
        self.base, self.ceiling, self.last = base, ceiling, base
        self.used = self.suppressed = 0
        self.gate = Interventions(seed, spent=base, null_windows=null_windows, randomize=False)

    monkeypatch.setattr(PaidWindow, "__init__", fixed)
    root = tmp_path / "book"
    initialize(root)
    with journal(root) as owner:
        yield Lab(owner, 200)


def post(a, op, **kw):
    body = dict(action="home", op=op, **kw)
    if op != "open":
        body.setdefault("sha256", a.owner.current.digest)
    r = a.apply(body)
    assert r["physical_authority"] is False
    assert r["sha256"] == a.owner.current.digest
    return json.loads(json.dumps(r, allow_nan=False))


def lesson(a, limit=40):
    for _ in range(limit):
        out = post(a, "step")
        if out["event"]["stop"]:
            return out
    pytest.fail("no decision by the limit")


def preview(a, text=EXAMPLE, edge=FREE):
    before = a.owner.current
    result = post(a, "plan", text=text, edge=edge)["report"]
    assert a.owner.current == before
    assert ("token" in result) == (result["status"] == "ready")
    return result


def test_every_allowed_configuration_and_forbidden_direct_contact():
    assert plan((), INITIAL, Boundary()).decision == "learning"
    family = CLASSES[DOMAIN[38]]
    withheld = plan(family, INITIAL, Boundary())
    assert withheld.decision == "identify" and withheld.feasible == family
    assert withheld.common.first is None
    assert plan(family, ("ABCDE",), Boundary()).decision == "impossible"
    assert plan((38,), INITIAL, Boundary(limit=9)).decision == "budget"
    assert plan((38,), INITIAL, Boundary("001")).decision == "impossible"
    for focus in (6, 22, 38):
        for guard in (0, 1, 2, None):
            bounds = Boundary("0??", "?0?", guard)
            r = plan((focus,), INITIAL, bounds)
            assert r.cost == 10 and r.decision == "ready"
            p = r.common.first
            assert p and p.conforms(INITIAL, bounds)
            assert not {guard, focus // 16}.intersection(p.keys)
            run = execute(focus, p)
            assert run.states == p.states and run.pressed == 10 and run.observed == 33
            assert run.status == "done"
            assert execute(focus ^ 15, p).pressed == 0
    # One key can still have a shared effect under some non-parity hypotheses.
    pairs = [x for x in CLASSES.values() if len(x) == 2]
    for pair in pairs:
        r = plan(pair, ("ABA",), Boundary())
        assert r.common.total == 4
        p = r.common.first
        assert all(execute(m, p).status == "done" and m // 16 not in p.keys for m in pair)
        assert plan(pair, ("ABC",), Boundary()).decision == "identify"


def test_clauses_are_local_and_switch_counts_are_exact():
    p = Sequence((0, 0, 1, 1), (0, 5, 0, 6, 0))
    assert p.conforms(("ABA", "ABA"), Boundary())
    assert not p.conforms(("ABABA",), Boundary())
    assert not p.conforms(("ABA", "ABA"), Boundary(protected=1))
    assert not p.conforms(("ABA", "ABA"), Boundary(limit=3))
    assert not p.conforms(("ABA", "ABA"), Boundary(after="1??"))
    group = set(CLASSES[DOMAIN[6]] + CLASSES[DOMAIN[9]])
    for first in group:
        possible = {first}
        for n in range(17):
            assert {m for m in group if reachable(first, m, n)} == possible
            possible = {q for m in possible for q in ((m + 16) % 48, m ^ 15)}
    for invalid in ((0, 1), (None,), (True,), (-1,), (48,), (6, 6), (38, 6)):
        with pytest.raises(ValueError):
            plan(invalid, ("ABA",), Boundary())
    for bad in ((), ("A",), ("AA",), ("ABB",), ("xyz",)):
        with pytest.raises(ValueError):
            plan((38,), bad, Boundary())
    for fields in (
        ["000", "1?1", False, 3],
        ["??", "???", None, 2],
        ["???", "222", None, 1],
        ["???", "000", 3, 1],
        ["000", "???", None, True],
        ["???", "???", 1, 17],
        [],
    ):
        with pytest.raises(ValueError):
            Boundary.read(fields)


def test_virgin_to_first_receipt_across_multiple_sources(lab):
    a = lab
    zero = a.owner.current
    r = post(a, "open")
    assert r["home"]["next"]["action"] == "observe"
    assert r["home"]["light"]["measured"] == "???"
    assert preview(a)["status"] == "unknown"
    assert not post(a, "say", q="自主 你剛才做了什麼")["event"]
    assert not a.mind.models and a.owner.current == zero
    seq = []
    for _ in range(32):
        x = post(a, "step")
        seq.append(x["event"]["action"])
        assert Mind.recover(a.owner).pack() == a.owner.current.data
        if x["event"]["stop"]:
            break
    assert seq == ["observe"] * 6 + ["practice"] + ["lesson"] * 8 + ["sense"] * 5 + ["identify", "run"]
    page = x["report"]
    assert page["query"] == EXAMPLE and page["status"] == "completed" and "token" not in page
    assert tuple(page["words"]) == INITIAL
    assert page["choices"] == 16 and page["actors"] == ["C"]
    row = page["readings"][0]
    assert (row["count"], row["separate"], row["scope"], row["through"]) == (1, 1, 66, 798)
    assert row["first"] == row["last"] == dict(start=744, end=798, values=[7, 3] * 5 + [7])
    assert {e["text"] for e in page["examples"][0]["examples"]} == {"飛魚兩次", "流星兩次"}
    h = x["home"]
    assert h["light"]["reads"] == 262 and h["light"]["complete"] == 11
    assert h["light"]["trials"] == h["light"]["presses"] == 1
    assert h["history"][0]["actual"] == ["000", "101"] * 5 + ["000"]
    assert h["history"][0]["reads"] == 33
    assert h["covered"] == 1 and h["next"]["action"] == "lesson"
    y = Lab(lab.owner, 200)
    assert not y.mind.ready("track") and y.mind.trial_budget == 0
    assert post(y, "open")["home"] == h
    assert "試走" in y.reply("自主 代價")["text"]
    assert "10 次" in y.reply("自主 上次")["text"]
    assert "1 段" in y.reply("自主 如果 " + EXAMPLE)["text"]


def test_private_stream_is_not_filled_and_absence_is_distinct_from_impossibility(lab):
    save(lab, Summary(25, 1_000_000_000, 7, True, 0))
    before = lab.owner.current
    event = lesson(lab)
    assert event["event"]["action"] == "wait" and lab.owner.current == before
    for i in range(2, 81):
        save(lab, Summary(i * 25, i * 1_000_000_000, 7 if i % 4 in (1, 2) else 3, False, 0))
    x = lesson(lab)
    assert x["event"]["action"] == "run"
    r = x["report"]["readings"]
    assert len(r) == 1 and r[0]["kind"] == "live" and r[0]["limited"]
    assert r[0]["scope"] == 16 and r[0]["through"] == 80
    assert "movement" not in lab.mind.living.streams
    assert post(lab, "open")["home"]["material"]["at"] == 80
    assert Mind.recover(lab.owner).pack() == lab.owner.current.data


def test_preview_requires_fresh_evidence_authority_and_single_use(lab):
    x = lesson(lab)
    before = lab.owner.current
    assert preview(lab, edge=["000", "000", 0, 9])["status"] == "budget"
    assert preview(lab, edge=["001", "???", None, 16])["status"] == "impossible"
    assert preview(lab, "序023三次")["status"] == "unknown"
    p = preview(lab, edge=["000", "000", 0, 10])
    assert p["choices"] == 1 and p["path"]["keys"] == ["B"] * 10
    post(lab, "say", q="如果 " + EXAMPLE)
    with pytest.raises(ValueError):
        post(lab, "test", token=p["token"])
    assert lab.owner.current == before
    t = preview(lab)["token"]
    with pytest.raises(ValueError):
        post(Lab(lab.owner, 200), "test", token=t)
    assert lab.owner.current == before
    post(lab, "name", name="交替", rule=INITIAL[0])
    with pytest.raises(ValueError):
        post(lab, "step", sha256=x["sha256"])
    with pytest.raises(ValueError):
        post(lab, "test", token=t)
    assert preview(lab)["status"] == "unknown"
    renamed = preview(lab, "交替兩次")
    assert renamed["words"] == list(INITIAL)
    a = post(lab, "test", token=renamed["token"])
    assert not a["home"]["history"][0]["automatic"]
    with pytest.raises(ValueError):
        post(lab, "test", token=renamed["token"])
    assert lab.owner.current.generation == before.generation + 2


def test_two_windows_cannot_confirm_the_same_plan_twice(lab):
    lesson(lab)
    a = lab.owner.current
    token = preview(lab)["token"]
    gate = threading.Barrier(2)

    def run(_):
        gate.wait(timeout=4)
        try:
            lab.apply(dict(action="home", op="test", token=token, sha256=a.digest))
            return 1
        except ValueError:
            return 0

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(run, [0, 1])) == [0, 1]
    assert lab.owner.current.generation == a.generation + 1
    assert Mind.recover(lab.owner).pack() == lab.owner.current.data


def test_hidden_switch_stops_and_relearning_is_not_free(lab):
    lesson(lab)
    old = preview(lab)
    post(lab, "redirect")
    after = preview(lab)
    assert after["token"] != old["token"]
    assert {k: v for k, v in after.items() if k != "token"} == {
        k: v for k, v in old.items() if k != "token"
    }
    outcome = post(lab, "test", token=after["token"])["home"]
    row = outcome["history"][0]
    assert row["actual"] == ["000", "100"] and row["expected"]["states"][1] == "101"
    assert row["presses"] == 1 and row["reads"] == 6 and row["result"] == "changed"
    a = Lab(lab.owner, 200)
    assert preview(a)["status"] == "stale" and "100" in post(a, "say", q="反例")["answer"]
    h = post(a, "step")["home"]
    assert h["light"]["options"] == ["A"] and h["light"]["presses"] == 2
    assert h["next"]["action"] == "run" and not h["covered"]
    assert lesson(a)["home"]["history"][0]["actual"] == ["000", "110"] * 5 + ["000"]
    post(a, "reverse")
    token = preview(a)["token"]
    failed = post(a, "test", token=token)["home"]["history"][0]
    assert failed["result"] == "start" and failed["presses"] == 0 and failed["reads"] == 3
    check = post(a, "verify")
    assert check["event"]["stop"] and check["home"]["light"]["options"] == []
    assert check["home"]["light"]["trials"] == 3 and check["home"]["light"]["presses"] == 2
    assert preview(a)["status"] == "learning"
    done = lesson(a)["home"]
    assert done["light"]["phase"] > 131 and done["light"]["presses"] == 3
    assert done["history"][0]["result"] == "done"
    assert Mind.recover(a.owner).pack() == a.owner.current.data


def test_forgotten_words_do_not_remove_the_pending_wire_check(lab):
    lesson(lab)
    post(lab, "name", name="交替", rule=INITIAL[0])
    post(lab, "redirect")
    post(lab, "test", token=preview(lab, "交替兩次")["token"])
    lab.apply(dict(action="life", op="forget", word="交替", sha256=lab.owner.current.digest))
    assert "交替" not in lab.owner.current.data.decode()
    a = Lab(lab.owner, 200)
    assert preview(a)["status"] == "stale"
    assert len(a.mind.retained().episodes) == 1
    # Dropping one demonstration removes dependent history, retaining only a nameless check.
    send(a, "remove", tick=a.mind.writing.lessons[-1].tick)
    b = Lab(lab.owner, 200)
    assert b.mind.crossings.pack() == [[], [], 1]
    assert post(b, "open")["home"]["next"]["action"] == "recheck"
    b.apply(dict(action="life", op="clear", confirm=life_room.CONFIRM, sha256=b.owner.current.digest))
    c = Lab(lab.owner, 200)
    assert c.mind.living is None and c.mind.crossings.pack() == [[], [], 1]
    assert not post(c, "verify")["home"]["light"]["blocked"]
    assert "crossings" not in json.loads(c.owner.current.data)


def test_clear_light_memory_forgets_routes_and_removes_old_authority(lab):
    lesson(lab)
    token = preview(lab)["token"]
    lab.apply(
        dict(
            action="joint",
            op="clear",
            source="lights",
            confirm=circuit_room.CLEAR,
            sha256=lab.owner.current.digest,
        )
    )
    b = Lab(lab.owner, 200)
    assert not b.mind.crossings.episodes and "crossings" not in json.loads(b.owner.current.data)
    assert preview(b)["status"] == "learning"
    with pytest.raises(ValueError):
        post(lab, "test", token=token)


def test_custom_instruction_and_name_conflict(lab):
    for _ in range(7):
        post(lab, "step")
    interact(lab, "track", "浪", "左")
    assert post(lab, "open")["home"]["next"]["action"] == "personal"
    prior = lab.owner.current
    assert post(lab, "step")["event"]["stop"] and lab.owner.current == prior
    for text, goal in (("雲", "右"), ("浪回聲", "左左"), ("雲回聲", "右右")):
        interact(lab, "track", text, goal)
    out = lesson(lab)
    assert out["report"]["query"] == "序023回聲"
    assert out["report"]["words"] == list(INITIAL) and out["home"]["language"]["lessons"] == 4
    assert preview(lab)["status"] == "unknown"
    post(lab, "name", name="浪", rule=INITIAL[0])
    assert preview(lab, "浪回聲")["status"] == "collision"
    assert preview(lab, "浪")["status"] == "collision"
    interact(lab, "track", "雲回聲", "左左")
    assert post(lab, "open")["home"]["next"]["action"] == "conflict"
    assert Mind.recover(lab.owner).pack() == lab.owner.current.data


def test_changed_bytes_are_checked_against_lessons_bench_and_routes(lab):
    lesson(lab)
    a = lab.mind
    archive = a.retained().pack()
    assert Trace.read(archive, a.clock, a.writing, a.living, a.fieldbook) == a.retained()
    overrides = {
        0: 0,
        1: "0" * 64,
        2: "序023",
        3: [],
        4: ["ABA"],
        5: ["???", "???", 0, 16],
        6: [],
        7: [1] * 10,
        8: [0] * 11,
        9: [0, 1],
        10: "changed",
        11: 7,
        12: 1,
    }
    for k, v in overrides.items():
        attempt = deepcopy(archive)
        attempt[0][0][k] = v
        with pytest.raises(ValueError):
            Trace.read(attempt, a.clock, a.writing, a.living, a.fieldbook)
    for cover in ([], [[22]], [[22, 22]] * 2, [[22, 22], [101]], [[999999]]):
        with pytest.raises(ValueError):
            Trace.read([archive[0], cover, None], a.clock, a.writing, a.living, a.fieldbook)
    # A superficially plausible transcript still contradicts zero simulator changes.
    attempt = deepcopy(archive)
    attempt[0][0][9:11] = [[0, 1], "changed"]
    attempt[1:] = [[], 1]
    with pytest.raises(ValueError):
        Trace.read(attempt, a.clock, a.writing, a.living, a.fieldbook)
    post(lab, "redirect")
    post(lab, "test", token=preview(lab)["token"])
    a = lab.mind
    archive = a.retained().pack()
    for pending in (None, True, 0, 3):
        with pytest.raises(ValueError):
            Trace.read([archive[0], archive[1], pending], a.clock, a.writing, a.living, a.fieldbook)


def test_many_reads_bounded_practice_and_recovery(lab):
    steps = []
    programs = set()
    a = lab
    for i in range(86):
        if i % 17 == 16:
            a = Lab(a.owner, 200)
        o = post(a, "step")
        steps.append(o["event"]["action"])
        if steps[-1] == "run":
            assert o["home"]["history"][0]["result"] == "done"
            shape = tuple(o["report"]["words"])
            assert shape not in programs
            programs.add(shape)
        if o["home"]["next"]["terminal"]:
            break
    assert len(programs) > 8 and len(a.mind.retained().episodes) == 8
    assert len(a.mind.retained().covered) == len(programs)
    assert not any(k == "run" and len(list(g)) > 3 for k, g in itertools.groupby(steps))
    assert Mind.recover(a.owner).pack() == a.owner.current.data
    # Both parsers must agree, including on unknown terms and new combinations.
    g = Interpreter(a.mind.writing, a.mind.living)
    for p in (*itertools.islice(g.candidates(), 10), g.understand("嘗試")[0]):
        assert p == read(a.mind.writing, a.mind.living, p.text)


def test_failed_write_blocks_further_operations(lab, monkeypatch):
    lesson(lab)
    token = preview(lab)["token"]
    prior = lab.owner.current
    before = lab.mind.pack()

    def broken(*args):
        raise OSError("simulated write failure")

    monkeypatch.setattr(lab.owner, "publish", broken)
    with pytest.raises(OSError):
        post(lab, "test", token=token)
    assert lab.revoked and lab.mind.pack() == before and lab.owner.current == prior
    with pytest.raises(RuntimeError):
        post(lab, "step")
    assert Mind.recover(lab.owner).pack() == before


def test_cli_cold_and_read_only(tmp_path):
    book = tmp_path / "lab"

    def cli(*args):
        return subprocess.run(
            [sys.executable, "-m", "tfcd.lab", "--store", str(book), *args],
            capture_output=True,
            text=True,
        )

    for bad in ("0", "129"):
        assert cli("--learn", bad).returncode == 2
    assert not book.exists()
    assert cli("--home").returncode == 2
    first = cli("--learn", "2")
    assert first.returncode == 0 and len(first.stdout.splitlines()) == 2
    with journal(book) as j:
        before = j.current
    reply = cli("--ask", "自主 進度", "--ask", "自主 上次")
    lines = [json.loads(row) for row in reply.stdout.splitlines()]
    assert len(lines) == 2 and all(not r["physical_authority"] and not r["keys"] for r in lines)
    assert "穿戴" in lines[0]["text"] and "還沒有" in lines[1]["text"]
    with journal(book) as j:
        assert j.current == before
