"""Prediction must survive the same gap, reboot and rehearsal boundaries as live memory."""

import json
import random
import subprocess
import sys
from copy import deepcopy
from fractions import Fraction

import pytest

from tfcd.agent import Learner
from tfcd.duration import BINS, KEEP, UNIT, Cue, Interval, Table, bucket, exposure, gates
from tfcd.intake import Summary
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.living import Life
from tfcd.timing import Timing
from tfcd.timing_room import CLEAR, inspect_timing


@pytest.fixture
def lab(tmp_path):
    path = tmp_path / "state"
    initialize(path)
    with journal(path) as owner:
        yield Lab(owner, 200)


def command(lab, op="show", **more):
    if op == "show":
        more.setdefault("horizon", 5)
    return lab.apply(dict(action="timing", op=op, sha256=lab.owner.current.digest, **more))["timing"]


def stream(lab, pattern, every=12, practice=0):
    sink = []
    port = Learner(lab, sink.append, every, practice)
    port.start()
    offset = 0 if not port.state else port.state.study.cursor
    for i, v in enumerate(pattern, offset + 1):
        port.observe(Summary(i, i * 10**9, v % 16, v >= 16, 0))
    port.close()
    return sink


def test_time_zero_age_minimum_and_exact_conditional_survival():
    rng = random.Random(3093)
    t = Table()
    q = Cue(6)
    for d in [2, 3, 7, 16, 11, 8, 4, 55, 129, 4, 16, 1600]:
        t = t.learn(Interval(q, d, True), t.predict(q))
        q = q.successor(rng.choice([i for i in range(8) if i != q.mask]), d)
    p = t.predict(q)
    assert p.chance(0, 1) == 0
    for age in (0, 1, 2, 3, 4, 8, 111, 2001):
        prev = 0
        survive = Fraction(1)
        for k in range(1, 513):
            if k + age >= 2:
                survive *= Fraction(UNIT - p.conditional[bucket(k + age)], UNIT)
            if k in [1, 2, 3, 4, 5, 7, 16, 39, 64, 128, 256, 512]:
                assert p.chance(age, k) == UNIT - int(survive * UNIT + Fraction(1, 2))
                assert p.chance(age, k) >= prev
                prev = p.chance(age, k)
        mid = p.median(age)
        assert (mid is None) == (prev < UNIT // 2)
        if mid is not None:
            assert p.chance(age, mid) >= UNIT // 2
            assert mid == 1 or p.chance(age, mid - 1) < UNIT // 2
    for horizon in (0, -1, True, 513, 3.2, "2"):
        with pytest.raises(ValueError):
            p.chance(0, horizon)


def test_tick_expansion_includes_cut_and_last_tick_only_once():
    unit = UNIT * UNIT
    for n in (*range(300), 1000, 10000):
        expected = [0] * 8
        for x in range(2, n + 1):
            b = max(i for i, lo in enumerate(BINS) if x >= lo)
            expected[b] += 1
            assert bucket(x) == b
        assert exposure(n) == tuple(expected)
        q = Cue(0)
        t = Table()
        pred = t.predict(q)
        for terminal in (False, True) if n >= 2 else (False,):
            scored = t.learn(Interval(q, n, terminal), pred)
            m = scored.metrics
            assert m.at_risk == max(0, n - 1) and m.seen == int(terminal)
            assert m.errors == ((m.at_risk - m.seen) * (unit // 256) + m.seen * (unit * 225 // 256),) * 5


def test_confirmation_gap_candidate_and_readonly(lab):
    zero = command(lab)
    assert not zero["enabled"]
    old = lab.owner.current.digest
    view = command(lab, "enable")
    assert view["cursor"] == 0 and view["forecast"] is None
    with pytest.raises(ValueError, match="stale"):
        lab.apply(dict(action="timing", op="show", sha256=old, horizon=5))
    initial = lab.owner.current.digest
    command(lab, "enable")
    assert initial == lab.owner.current.digest
    stream(lab, [16, 0, 0, 0, 7, 7, 1, 1, 2, 2])
    assert command(lab)["completed"] == 3
    assert command(lab)["forecast"] is None
    stream(lab, [3, 3, 3])
    info = command(lab, horizon=1)
    assert info["completed"] == 4 and info["risk"] == 6
    assert info["age"] == 1 and info["earliest"] == 2
    assert not info["forecast"]["probability"] and info["forecast"]["median"] >= 2
    assert "無法" in lab.reply("等待 1秒")["text"]
    stream(lab, [2])
    future = command(lab, horizon=1)
    assert future["earliest"] == 1 and future["forecast"]["probability"] > 0
    end = lab.owner.current
    for q, expected in (
        ("等待 還要多久", "感測秒"),
        ("等待 5秒？", "5 個"),
        ("等待 為什麼", "狀態 3"),
        ("等待 準嗎", "均方"),
        ("等待 513秒", "範圍"),
    ):
        answer = lab.reply(q)
        assert expected in answer["text"] and answer["physical_authority"] is False
        assert not answer["keys"] and end.digest == answer["sha256"]
    assert end == lab.owner.current
    stream(lab, [18])
    gap = command(lab)
    assert gap["censored"] == 1 and gap["risk"] == 7 and gap["forecast"] is None
    stream(lab, [2, 2])
    last = command(lab)
    assert last["age"] == 1 and last["completed"] == 4
    assert lab.mind.timing.current == Cue(2)
    assert lab.mind.timing.table.history[-1] == Interval(Cue(3, 2, 1, 2), 2, False)
    assert Lab(lab.owner, 200).mind.timing == lab.mind.timing


def test_late_attach_after_candidate_clear_and_public_life(lab):
    stream(lab, [16, 0, 7, 7, 2])
    assert not command(lab)["enabled"]
    t = command(lab, "enable")
    assert t["started"] == 5 and t["skipped"] == 2
    stream(lab, [2])
    assert lab.mind.timing.current == Cue(2)
    assert command(lab)["completed"] == 0
    stream(lab, [4, 4, 4])
    assert command(lab)["completed"] == 1
    assert Lab(lab.owner, 200).mind.timing == lab.mind.timing
    orig = lab.owner.current
    for bad in ["清除", "", True, None]:
        with pytest.raises(ValueError):
            command(lab, "disable", confirm=bad)
    for k in (True, 0, -10, 513, "3"):
        with pytest.raises(ValueError):
            command(lab, horizon=k)
    assert orig == lab.owner.current
    state = lab.mind.living.pack()
    assert not command(lab, "disable", confirm=CLEAR)["enabled"]
    assert b'"timing"' not in lab.owner.current.data
    assert Lab(lab.owner, 200).mind.living.pack() == state
    assert command(lab, "enable")["skipped"] == 4
    lab.apply(dict(action="life", op="clear", confirm="清除自主研習", sha256=lab.owner.current.digest))
    assert lab.mind.living is None and Lab(lab.owner, 200).mind.timing is None
    lab.apply(dict(action="life", op="advance", sha256=lab.owner.current.digest))
    assert command(lab)["public"]
    with pytest.raises(ValueError):
        command(lab, "enable")


def test_tentative_reloads_agree_across_archives_and_batch_sizes(tmp_path):
    seq = [16, 0] + [x for j in range(50) for x in [7, 7, 0, 0, 0]]
    seq[55:63] = [18, 17, 19, 3, 18, 2, 4, 4]
    seq.extend([7] * 72)
    outcomes = []
    for lim, practice in ((1, 0), (60, 0), (12, 48)):
        p = tmp_path / str(lim)
        initialize(p)
        for start in range(0, len(seq), 41):
            with journal(p) as owner:
                lab = Lab(owner, 200)
                if start == 0:
                    lab.apply(dict(action="chronicle", op="enable", sha256=owner.current.digest))
                    command(lab, "enable")
                stream(lab, seq[start : start + 41], lim, practice if not start else 0)
                assert lab.mind.timing.events == lab.mind.living.changes == lab.mind.chronicle.total
        with journal(p) as owner:
            lab = Lab(owner, 200)
            outcomes.append((command(lab), lab.mind.timing, lab.mind.chronicle))
    assert outcomes[0] == outcomes[1] == outcomes[2]
    assert outcomes[0][0]["waiting"] == 70


def test_prospective_change_in_rate_rebuilds_tree_and_drops_old_branch():
    t = Table()
    q = Cue(0)
    life = Life.create(live=True)
    timing = Timing.attach(life)
    removed = False
    for i in range(384):
        # A later relation with a different feature must be learned after expiration.
        mask = [0, 1, 3, 2][i % 4]
        variable = 1 if i < 128 else 2
        delay = 2 if mask & variable else 9
        assert mask == q.mask
        for _ in range(delay):
            life.listen(mask, life.clock + 1)
            timing = timing.follow(life)
        if i in (0, 4, 31, 32, 70, 96, 126, 203, 271, 272, 289, 383):
            assert timing.table == t
            assert Timing.read(json.loads(json.dumps(timing.pack())), life) == timing
            if i == 96:
                assert t.tree and t.tree.test == 0
            if i > 271:
                assert len(t.history) == KEEP
            if t.retired:
                removed = True
        t = t.learn(Interval(q, delay, True), t.predict(q))
        q = q.successor([0, 1, 3, 2][(i + 1) % 4], delay)
    assert removed and t.added - t.retired == len(gates(t.tree)) <= 7
    assert t.tree and t.tree.test == 1
    assert timing.current.mask == 2
    assert inspect_timing(life, timing)["forecast"]["path"][0]["label"] == "手臂活動"


def test_cannot_hide_a_confirmation_or_invent_a_boundary():
    state = Life.create(live=True)
    s = Timing.attach(state)
    for mask in (0, 0, 1, 1):
        state.listen(mask, state.clock + 1)
    with pytest.raises(ValueError):
        s.follow(state)
    with pytest.raises(ValueError):
        Timing.attach(Life.create())
    state = Life.create(live=True)
    s = Timing.attach(state)
    for k in [0, 0, 3, 3, 3, 3, 2, 2, 16, 0, 0, 0, 7, 7, 0]:
        state.listen(k, state.clock + 1)
        s = s.follow(state)
    clean = s.pack()
    assert Timing.read(clean, state) == s
    for path, v in [
        ([0], False),
        ([0], 2),
        ([1], 1),
        ([2], state.study.cursor - 1),
        ([3, 0], True),
        ([3, 2], 1),
        ([3, 3], 3),
        ([3, 1, 0], 0),
        ([3, 1, 1], 1),
        ([3, 1, 2, 0], True),
        ([3, 1, 2, 0], 999),
        ([3, 4, 0, 0], True),
        ([3, 4, 0], [1, 2]),
        ([3, 4, 1, 4], 0),
        ([3, 4, 1, 5], 1),
        ([3, 4, 2, 5], True),
        ([3, 4, 3, 0], 5),
        ([4], state.study.cursor),
        ([5], []),
        ([5, 1], 2),
        ([5, 3], True),
        ([5], None),
    ]:
        data = deepcopy(clean)
        node = data
        for index in path[:-1]:
            node = node[index]
        node[path[-1]] = v
        with pytest.raises(ValueError):
            Timing.read(data, state)
    assert s.pack() == clean


def test_commands_one_store_real_processes(tmp_path):
    path = tmp_path / "nested" / "live"

    def call(name, *args, data=b"", code=0):
        result = subprocess.run(
            [sys.executable, "-m", "tfcd." + name, "--store", str(path), *args],
            input=data,
            capture_output=True,
            timeout=20,
        )
        assert result.returncode == code, result.stderr
        if not code:
            return json.loads(result.stdout.splitlines()[-1])

    call("timing_cli", "--on", "--json")
    call("chronicle_cli", "--on", "--json")
    records = [
        (
            json.dumps(
                dict(
                    at_ns=i * 40_000_000,
                    torso=[10 if i % 2 and i // 50 % 2 else 0, 0, 8],
                    arm=[0, 0, 9],
                    leg=[0, 0, 10],
                )
            )
            + "\n"
        ).encode()
        for i in range(25 * 36)
    ]
    for module, a, b, flags in [
        ("life_feed", 0, 8, ["--listen"]),
        ("intake", 8, 15, []),
        ("agent", 15, 28, ["--practice", "24"]),
        ("life_feed", 28, 36, ["--listen"]),
    ]:
        call(module, *flags, data=b"".join(records[25 * a : 25 * b]))
    report = call("timing_cli", "--within", "4", "--json")
    assert report["timing"]["completed"] == report["timing"]["risk"] == 17
    assert report["timing"]["horizon"] == 4 and report["timing"]["forecast"]
    call("timing_cli", "--off", "bad", code=2)
    assert report == call("timing_cli", "--within", "4", "--json")
    call("timing_cli", "--off", CLEAR, "--json")
    with journal(path) as owner:
        mind = Lab(owner, 200).mind
        assert mind.chronicle.total == 18 and mind.timing is None
