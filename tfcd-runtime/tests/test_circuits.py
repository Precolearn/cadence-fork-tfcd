"""Boundaries between observation, active identification, historical words, and control."""

import itertools
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from random import Random

import pytest

from tfcd.circuit_lesson import HISTORY, Fieldbook, Goal, passive, public_value
from tfcd.circuit_room import comparisons, view
from tfcd.circuits import (
    CLASSES,
    DOMAIN,
    MECHANISMS,
    Intervention,
    Reasoner,
    diagnose,
    goal_plan,
    perform,
    prepare,
    pulse,
)
from tfcd.experience import tape
from tfcd.intervals import GAP, INVALID
from tfcd.journal import initialize, journal
from tfcd.lab import Lab


def observed(rule, n):
    i, table = divmod(rule, 16)
    state = [n // (2**j) % 2 for j in range(3)]
    ab = state.copy()
    del ab[i]
    state[i] = (table // (2 ** (ab[0] + 2 * ab[1]))) % 2
    return sum((2**j) * s for j, s in enumerate(state))


def reaction(rule, n, site):
    changed = n ^ 2**site
    if rule // 16 == site:
        return changed
    return observed(rule, changed)


def trained():
    book = Fieldbook()
    assert book.advance("lights", 256, True) == 131
    return book


def cmd(lab, op, source="lights", **opts):
    params = dict(action="joint", op=op, source=source, **opts)
    if op != "open":
        params.setdefault("sha256", lab.owner.current.digest)
    return lab.apply(params)


def test_full_support_is_not_a_direction():
    assert Counter(len(v) for v in CLASSES.values()) == {0: 1, 1: 30, 2: 6, 3: 2}
    assert CLASSES[DOMAIN[6]] == (6, 22, 38)
    assert all(len({passive(i, t) for i in (6, 22, 38)}) == 1 for t in range(200))
    assert all(len({passive(i, t) for i in (9, 25, 41)}) == 1 for t in range(200))
    assert not set(passive(9, t) for t in range(100)) & set(passive(38, t) for t in range(100))
    assert diagnose(0, ()) is None
    assert goal_plan(0, (), 1, 1) == ("learning", None)


def test_simulator_and_information_choice():
    for r in MECHANISMS:
        support = sorted({observed(r, n) for n in range(8)})
        assert len(support) == 4
        assert sum(2**v for v in support) == DOMAIN[r]
        for s in range(8):
            assert prepare(r, s) == observed(r, s)
        group = CLASSES[DOMAIN[r]]
        guesses = []
        for n, j in itertools.product(support, range(3)):
            outcomes = [reaction(m, n, j) for m in group]
            assert reaction(r, n, j) == pulse(r, n, j)
            sizes = Counter(outcomes).values()
            guesses.append((max(sizes), sum(k * k for k in sizes), n, j))
        choice = diagnose(DOMAIN[r], group)
        assert choice is not None and (choice.worst, choice.base, choice.site) == (
            min(guesses)[0],
            *min(guesses)[2:],
        )
        arm = Reasoner(DOMAIN[r])
        act = perform(r, choice)
        arm.accept(act, 123)
        assert arm.options() == (r,)
        if len(group) > 1:
            assert arm.accept(act, 124) == "confirmed"
            assert len(arm.tests) == 1
        with pytest.raises(ValueError):
            pulse(r, next(n for n in range(8) if n not in support), 0)


def test_exhaustive_goal_without_target_press():
    labels = set()
    for d, grp in CLASSES.items():
        if not grp:
            continue
        starts = [k for k in range(8) if d >> k & 1]
        for count in range(1, len(grp) + 1):
            for candidates in itertools.combinations(grp, count):
                for i, g in itertools.product(range(3), (0, 1)):
                    a = [v for v in starts if v >> i & 1 != g]
                    works = {}
                    for v, j in itertools.product(a, range(3)):
                        if j != i:
                            works[v, j] = [reaction(rule, v, j) >> i & 1 == g for rule in candidates]
                    common = [k for k, yes in works.items() if all(yes)]
                    some = any(any(x) for x in works.values())
                    status, plan = goal_plan(d, candidates, i, g)
                    labels.add(status)
                    if common:
                        assert status == "ready" and plan and (plan.base, plan.site) == min(common)
                        assert plan.site != i and all(y >> i & 1 == g for y in plan.outcomes)
                    else:
                        assert plan is None
                        assert status == ("ambiguous" if some else "blocked" if a else "no_start")
    assert labels == {"ambiguous", "blocked", "ready", "no_start"}


def test_no_charge_to_passive_subsystem_and_unannounced_switches():
    s = trained()
    b = s.bench
    original = s.pages["lights"].pack()
    assert b.plan(Goal(2, 1)) == ("ambiguous", None)
    assert b.attempt(None, 131).trial == Intervention(0, 0, 0, 5)
    assert b.attempt(Goal(2, 1), 131).success
    prior = b.reasoning.pack()
    b.change("redirect")
    assert b.reasoning.pack() == prior
    old = b.attempt(Goal(2, 1), 131)
    assert not old.success and old.effect == "replaced" and old.updated == (6,)
    assert b.plan(Goal(2, 1)) == ("blocked", None)
    b.change("reverse")
    paused = b.attempt(None, 131)
    assert paused.effect == "suspended" and paused.trial == Intervention(0, 0, 1, None)
    assert b.plan(None) == ("learning", None)
    assert s.pages["lights"].pack() == original
    assert (b.trials, b.presses, b.revised) == (4, 3, 2)
    assert view(s, "lights")["bench"]["verified"] == 21
    assert s.advance("lights", 256, True) == 3
    assert not b.reasoning.options()
    while not b.reasoning.options():
        s.advance("lights", 256, True)
    assert b.reasoning.options() == (9, 25, 41)
    assert b.attempt(None, s.pages["lights"].rounds).updated == (9,)
    assert Fieldbook.read(s.pack()) == s


def test_same_parity_after_restart_must_still_require_fresh_evidence():
    s = trained()
    b = s.bench
    b.change("reverse")
    assert b.attempt(None, 131).effect == "suspended"
    b.change("reverse")
    assert b.trials == 1 and b.presses == 0
    s = Fieldbook.read(s.pack())
    s.advance("lights", 72, False)
    assert not s.bench.reasoning.options()
    for _ in range(4):
        s.advance("lights", 256, False)
        if s.bench.reasoning.options():
            break
    assert s.bench.reasoning.options() == (6, 22, 38)
    assert Fieldbook.read(s.pack()) == s


def test_counterexamples_are_bounded_and_survive_success():
    s = trained()
    b = s.bench
    b.attempt(None, 131)
    for _ in range(HISTORY + 4):
        b.change("redirect")
        b.attempt(None, 131)
        assert b.attempt(None, 131).effect == "confirmed"
        assert Fieldbook.read(s.pack()) == s
    assert b.revised == HISTORY + 4 and len(b.contrary) == HISTORY
    assert [n for n, _ in b.contrary] == list(range(10, 2 * (HISTORY + 5), 2))
    assert len(json.dumps(s.pack())) < 12000


def test_words_survive_withdrawal_and_compatible_is_not_authority():
    s = trained()
    s.remember("lights", 2, "異色")
    previous = deepcopy(s.words["異色"])
    s.bench.change("reverse")
    s.advance("lights", 256, True)
    assert s.words["異色"] == previous
    assert s.pages["lights"].joint.rules.tables[2].code is None
    for source, n, agree, total in (("movement", 256, 13, 22), ("electric", 128, 9, 11)):
        assert s.advance(source, n, False) == n
        copy = deepcopy(s)
        word = comparisons(s, s.pages[source])[0]
        assert (word["tested"], word["matching"], word["conflicts"]) == (total, agree, total - agree)
        assert word["example"] not in word["compatible"] and not view(s, source)["bench"]
        assert copy == s == Fieldbook.read(s.pack())
    s.forget("lights")
    assert not s.words and not s.bench.controls and sorted(s.pages) == ["electric", "movement"]


def test_skip_missing_minutes_without_filling():
    data = tape("electric")
    missing = next(k for k, v in enumerate(data) if v % GAP == INVALID)
    following = next(k for k in range(missing, len(data)) if data[k] % GAP != INVALID)
    assert public_value("electric", missing) == (following + 1, data[following] % GAP, True)
    assert public_value("electric", len(data)) is None
    assert public_value("movement", len(tape("movement"))) is None


def test_bootstrap_read_only_queries_and_reopen(tmp_path):
    path = tmp_path / "lab"
    initialize(path)
    with journal(path) as j:
        lab = Lab(j, 223)
        at = j.current.digest
        idle = lab.apply({"action": "view"})["view"]
        assert not idle["ready"] and not idle["entries"] and not lab.mind.models
        assert idle["position"] == (2, 2)
        assert cmd(lab, "open")["field"]["steps"] == 0
        assert cmd(lab, "prepare", goal=None)["plan"]["status"] == "learning"
        assert j.current.digest == at
        assert cmd(lab, "read", steps=256, stop=True)["elapsed"] == 131
        cmd(lab, "name", site=2, word="因果")
        cmd(lab, "name", site=2, word="異色")
        at = j.current.digest
        assert "11 次" in lab.reply("主動感知 名稱 因果")["text"]
        assert "A、B、C" in lab.reply("主動感知 因果")["text"]
        assert cmd(lab, "if", question="01?")["question"]["under_remaining_rules"] == (6,)
        assert "011" in lab.reply("主動感知 如果 01?")["text"]
        assert cmd(lab, "if", question="001")["question"]["contradicted"]
        assert j.current.digest == at
        plan = cmd(lab, "prepare", goal=None)["plan"]
        assert j.current.digest == at
        out = cmd(lab, "test", token=plan["token"])
        assert out["physical_authority"] is False and out["field"]["bench"]["remaining"] == ["C"]
        cmd(lab, "redirect")
        action = cmd(lab, "prepare", goal=[2, 1])["plan"]
        assert cmd(lab, "test", token=action["token"])["field"]["bench"]["latest"]["success"] is False
        plan = cmd(lab, "prepare", goal=None)["plan"]
        cmd(lab, "test", token=plan["token"])
        before = cmd(lab, "read", "movement", steps=256, stop=False)
        at = j.current.digest
    with journal(path) as j:
        lab = Lab(j, 223)
        assert at == j.current.digest
        assert "9 次不符" in lab.reply("主動感知 穿戴紀錄 異色")["text"]
        answer = lab.apply({"action": "ask", "text": "主動感知 反例"})["answer"]
        assert (
            answer["path"] == []
            and "改 A，得到 100" in answer["text"]
            and not answer["physical_authority"]
        )
        assert cmd(lab, "open", "movement")["field"] == before["field"]
        assert len(cmd(lab, "open")["field"]["bench"]["revisions"]) == 1
        cmd(lab, "forget", word="因果")
        cmd(lab, "clear", confirm="清除這組觀測")
        assert cmd(lab, "open")["field"]["steps"] == 0
        info = cmd(lab, "open", "movement")["field"]
        assert info["steps"] == 256 and not info["words"]


def test_rejects_forged_limits_stale_or_replayed_offers(tmp_path):
    p = tmp_path / "lab"
    initialize(p)
    with journal(p) as j:
        lab = Lab(j, 223)
        cmd(lab, "read", steps=256, stop=True)
        for revoke in (
            lambda: cmd(lab, "cancel"),
            lambda: cmd(lab, "open"),
            lambda: cmd(lab, "if", question="???"),
            lambda: lab.reply("主動感知 進度"),
            lambda: lab.apply({"action": "view"}),
        ):
            offer = cmd(lab, "prepare", goal=None)["plan"]
            revoke()
            with pytest.raises(ValueError):
                cmd(lab, "test", token=offer["token"])
        stale = j.current.digest
        cmd(lab, "read", steps=1, stop=False)
        stable = j.current.digest
        for op, kw in [
            ("read", dict(steps=257, stop=False)),
            ("read", dict(steps=0, stop=True)),
            ("read", dict(steps=1, stop=1)),
            ("read", dict(steps=True, stop=False)),
            ("read", dict(steps=1, stop=True, sha256=stale)),
            ("read", dict(steps=1, stop=True, truth=5)),
            ("open", dict(source="device")),
            ("name", dict(site=3, word="異色")),
            ("name", dict(site=2, word="1異色")),
            ("name", dict(site=2, word="亮" * 13)),
            ("if", dict(question="*?1")),
            ("test", dict(token="0" * 32)),
            ("prepare", dict(goal=[0, False])),
            ("prepare", dict(goal=[-1, 1])),
            ("prepare", dict(goal=[1, 2])),
            ("prepare", dict(source="electric", goal=None)),
            ("test", dict(source="movement", token="")),
            ("reverse", dict(source="movement")),
            ("clear", dict(confirm="yes")),
        ]:
            with pytest.raises(ValueError):
                cmd(lab, op, **kw)
            assert j.current.digest == stable
        t = cmd(lab, "prepare", goal=None)["plan"]["token"]
        cmd(lab, "test", token=t)
        with pytest.raises(ValueError):
            cmd(lab, "test", token=t)
        assert cmd(lab, "open")["field"]["bench"]["trials"] == 1


def test_concurrent_test_has_single_winner(tmp_path):
    p = tmp_path / "lab"
    initialize(p)
    with journal(p) as j:
        lab = Lab(j, 223)
        cmd(lab, "read", steps=256, stop=True)
        t = cmd(lab, "prepare", goal=None)["plan"]["token"]
        at = j.current.digest
        barrier = threading.Barrier(2)

        def race():
            barrier.wait(timeout=5)
            try:
                return cmd(lab, "test", sha256=at, token=t)["field"]["bench"]["presses"]
            except ValueError:
                return 0

        with ThreadPoolExecutor(max_workers=2) as pool:
            assert sorted(pool.map(lambda _: race(), range(2))) == [0, 1]
        assert cmd(lab, "open")["field"]["bench"]["verified"] == 6


def test_rejects_impossible_history():
    s = trained()
    s.remember("lights", 2, "異色")
    s.bench.attempt(None, 131)
    s.bench.change("redirect")
    s.bench.attempt(None, 131)
    s.advance("electric", 90, False)
    for keys, val in [
        (("bench", 0), 38),
        (("bench", 3), 1),
        (("bench", 4), 1),
        (("bench", 5), 0),
        (("bench", 7), []),
        (("bench", 7, 0, 0), 0),
        (("bench", 7, 0, 1, 4, 3), 7),
        (("words", "異色", 2, 2, 2, 2), 110),
        (("words", "異色", 2, 2, 0, 1), 5),
        (("pages", "electric", 1), 91),
        (("pages", "electric", 6, 0, 8), True),
        (("pages", "lights", 6, 1, 1), 7),
        (("pages", "lights", 6, -1, 4), 7),
        (("pages", "lights", 6, -1, 3), 3),
        (("pages", "lights", 1), 132),
    ]:
        bad = deepcopy(s.pack())
        ptr = bad
        for key in keys[:-1]:
            ptr = ptr[key]
        ptr[keys[-1]] = val
        with pytest.raises(ValueError):
            Fieldbook.read(bad)


def test_random_segments_and_restarts():
    s = Fieldbook()
    r = Random(13893)
    for k in range(140):
        kind = r.choice(("lights", "movement", "electric"))
        if k % 6 == 1:
            s.bench.change(r.choice(("redirect", "reverse")))
        if k % 4 == 0 and s.bench.reasoning.options():
            s.bench.attempt(None, s.view("lights").rounds)
        s.advance(kind, r.randrange(1, 100), bool(k % 2))
        assert Fieldbook.read(s.pack()) == s
