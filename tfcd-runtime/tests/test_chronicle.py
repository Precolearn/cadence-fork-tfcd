import json
import subprocess
import sys
from base64 import b64encode
from copy import deepcopy
from dataclasses import replace
from random import Random

import pytest

from tfcd.chronicle import CAPACITY, Chronicle
from tfcd.chronicle_room import CLEAR
from tfcd.intake import Summary, save
from tfcd.intervals import Event
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.life_feed import Reader
from tfcd.living import Life
from tfcd.utter_cli import teach


@pytest.fixture
def lab(tmp_path):
    folder = tmp_path / "stream"
    initialize(folder)
    with journal(folder) as owner:
        yield Lab(owner, 200)


def action(lab, op, name="chronicle", **kw):
    return lab.apply(dict(action=name, op=op, sha256=lab.owner.current.digest, **kw))


def find(lab, q="ABA", *, since=None, until=None, literal=True):
    r = action(lab, "rule" if literal else "ask", text=q, since=since, until=until)
    assert r["physical_authority"] is False and "token" not in r
    return r["result"]


def stream(lab, values):
    n = lab.mind.living.study.cursor if lab.mind.living else 0
    for i, y in enumerate(values):
        for j in range(2):
            n += 1
            save(lab, Summary(n * 25, n * 10**9, y, i == j == 0, 0))


def test_absent_in_ordinary_memory_and_late_activation(lab):
    with pytest.raises(ValueError):
        action(lab, "show")
    assert not lab.owner.current.data
    stream(lab, [0, 7] * 15)
    old = lab.owner.current
    doc = json.loads(old.data)
    assert doc["schema"] == 18 and "chronicle" not in doc
    assert find(lab)["total"] == 14 and find(lab)["partial"]
    assert lab.owner.current == old
    info = action(lab, "enable")["chronicle"]
    assert info["enabled"] and info["dropped"] == 14 and info["first"] == 30
    assert json.loads(lab.owner.current.data)["schema"] == 21
    same = lab.owner.current
    action(lab, "enable")
    assert lab.owner.current == same
    stream(lab, [0, 7] * 15)
    reopened = Lab(lab.owner, 200)
    assert find(reopened)["total"] == 42
    r = find(reopened, since=30)
    assert not r["partial"] and r["events"] == 46
    assert r["gap"] == r["edge"] == 1
    assert find(reopened, until=29)["partial"]
    assert find(reopened, until=29)["total"] == 0
    before = reopened.owner.current
    with pytest.raises(ValueError):
        action(reopened, "disable", confirm="")
    with pytest.raises(ValueError):
        reopened.apply(dict(action="chronicle", op="disable", confirm=CLEAR, sha256=old.digest))
    assert reopened.owner.current == before
    info = action(reopened, "disable", confirm=CLEAR)["chronicle"]
    assert not info["enabled"] and info["dropped"] == 44
    assert find(reopened)["total"] == 14
    assert "chronicle" not in json.loads(lab.owner.current.data)
    info = action(reopened, "enable")["chronicle"]
    assert info["dropped"] == 44


def test_named_episode_has_no_effect_on_action_or_memory(lab):
    action(lab, "enable")
    assert not find(lab)["total"]
    stream(lab, [0, 7] * 16)
    action(lab, "remember", "life", word="交替", rule="ABA")
    stream(lab, [0, 1, 2] * 9)
    teach(lab, 14)
    r = Lab(lab.owner, 200)
    old = r.owner.current
    a = find(r, "交替", literal=False)
    assert a == dict(find(r), text=a["text"])
    assert a["total"] == 30 and a["separate"] == 10
    assert a["first"] == dict(start=2, end=6, values=(0, 7, 0))
    assert a["last"] == dict(start=60, end=64, values=(7, 0, 7))
    assert a["following"] == [14, 0, 0, 0, 0, 0, 0, 15] and a["gap"] == 1 and not a["edge"]
    b = find(r, "交替兩次", literal=False)
    assert b["rules"] == ("ABA", "ABA") and (b["total"], b["separate"]) == (28, 6)
    assert find(r, "陌生", literal=False)["status"] == "unknown"
    assert find(r, since=3, until=7)["total"] == 0
    assert find(r, since=2, until=6)["edge"] == 1
    for kw in (dict(since=0), dict(since=True), dict(since=8, until=6), dict(until=119), dict(q="AAB")):
        with pytest.raises(ValueError):
            find(r, **kw)
    assert old == r.owner.current and old.data == r.mind.pack()
    action(r, "clear", "life", confirm="清除自主研習")
    reopened = Lab(lab.owner, 200)
    assert not reopened.mind.chronicle and not reopened.mind.living
    assert len(reopened.mind.writing.lessons) == 14
    action(reopened, "advance", "life")
    with pytest.raises(ValueError):
        action(reopened, "enable")


def test_sync_and_background_receivers_match(tmp_path):
    def process(name):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "tfcd.chronicle_cli",
                "--store",
                str(tmp_path / name),
                "--on",
                "--json",
            ],
            capture_output=True,
            check=True,
        )
        assert json.loads(result.stdout)["chronicle"]["enabled"]

    process("sync")
    process("queued")
    with journal(tmp_path / "sync") as f, journal(tmp_path / "queued") as g:
        a, b = Lab(f, 200), Lab(g, 200)
        reader = Reader(a)
        for i in range(2500):
            x = (6 if i % 2 else -6) if (i // 50) % 2 else 0
            value = json.dumps(dict(at_ns=40_000_000 * i, torso=[x, 0, 9], arm=[0, 0, 9], leg=[0, 0, 9]))
            r = reader.append(value.encode())
            if r:
                save(b, Summary(i + 1, r["at_ns"], r["mask"], r["segment"], r["discarded"]))
                assert f.current == g.current
        assert find(a)["total"] == 48
        assert Mind.recover(f).chronicle == Mind.recover(g).chronicle
    p = [sys.executable, "-m", "tfcd.chronicle_cli", "--store", str(tmp_path / "sync"), "--json"]
    out = subprocess.run([*p, "--rule", "ABA", "--until", "8"], capture_output=True, check=True)
    assert json.loads(out.stdout)["result"]["total"] == 2
    assert subprocess.run([*p, "--off", "wrong"], capture_output=True).returncode == 2
    out = subprocess.run([*p, "--off", CLEAR], capture_output=True, check=True)
    assert not json.loads(out.stdout)["chronicle"]["enabled"]


def test_eviction_keeps_longest_possible_suffix_with_variable_delays():
    rng = Random(71391)
    record = []
    log = Chronicle()
    t = 0
    for i in range(12000):
        t += rng.choice([2, 3, 9, 10, 1025, 1026, 2**21, 2**47])
        e = Event(t, (i * 3) % 8, not (i % 39))
        record.append(e)
        log = log.push(e)
        assert len(log.data) <= CAPACITY
        if i % 433 == 0 or i == 11999:

            def size(j):
                n = (
                    ((record[j].at - record[j - 1].at - 2) << 4)
                    | (int(record[j].first) << 3)
                    | record[j].state
                )
                return max(1, (n.bit_length() + 6) // 7)

            expected = 1 + sum(size(j) for j in range(log.dropped + 1, i + 1))
            assert len(log.data) == expected
            if log.dropped:
                assert expected + size(log.dropped) > CAPACITY
            assert list(log.events()) == record[log.dropped :]
            assert log.size == i + 1 - log.dropped
    assert log.dropped > 8000
    with pytest.raises(ValueError):
        log.push(Event(t + 2, record[-1].state, False))
    assert len(Chronicle().push(Event(2, 0, True)).push(Event(2**63 - 1, 1, False)).data) == 11


def test_rolling_history_left_edge_is_not_a_measurement_gap():
    agent = Life.create(live=True)
    log = Chronicle()
    for i in range(441):
        agent.listen((i // 2) % 8, i)
        log = log.follow(agent)
    assert agent.changes == 220
    assert Chronicle.read(log.pack(), Life.read(agent.pack())) == log
    assert sum(e.first for e in log.events()) == 1
    # An older row lies outside the 16 time-stamped changes but inside
    # the predictor's history. A fabricated state still has to be rejected.
    bad = bytearray(log.data)
    bad[90] = 6
    with pytest.raises(ValueError):
        Chronicle.read(replace(log, data=bytes(bad)).pack(), agent)


def test_rejects_impossible_or_noncanonical_records(lab):
    action(lab, "enable")
    stream(lab, [0, 1, 0, 1, 2, 7, 4, 3])
    log, state = lab.mind.chronicle, lab.mind.living
    total, dropped, start, end, code = log.pack()
    invalid = [
        [total, dropped, start, end, b64encode(b).decode()]
        for b in (
            bytes([8, 128, 0]) + log.data[2:],
            log.data + b"\x80",
            bytes([0]) + log.data[1:],
            bytes([8, 0]) + log.data[2:],
            bytes([8, 2]) + log.data[2:],
            bytes([8, 9]) + log.data[2:],
            bytes([8, 129]) + b"\x80" * 10 + bytes([1]),
            bytes([24]) + log.data[1:],
            log.data[:-1],
            b"." * (CAPACITY + 1),
        )
    ]
    for field, wrong in enumerate([total + 1, True, start - 1, end - 1, code + "$"]):
        item = log.pack()
        item[field] = wrong
        invalid.append(item)
    for item in invalid:
        with pytest.raises(ValueError):
            Chronicle.read(item, state)
    with pytest.raises(ValueError):
        Chronicle.read(log.pack(), None)
    with pytest.raises(ValueError):
        Chronicle.read(log.pack(), Life.create())
    with pytest.raises(ValueError):
        Chronicle().follow(state)
    with pytest.raises(ValueError):
        Chronicle.attach(Life.create())
    with pytest.raises(ValueError):
        Chronicle().push(Event(1, 5, True))


def test_failed_publish_does_not_advance_the_previous_suffix(lab, monkeypatch):
    action(lab, "enable")
    stream(lab, [0, 1, 0])
    save(lab, Summary(175, 7 * 10**9, 1, False, 0))
    before = deepcopy(lab.mind.chronicle)
    old = lab.owner.current

    def fail(tick, data):
        raise OSError("unavailable")

    monkeypatch.setattr(lab.owner, "publish", fail)
    with pytest.raises(OSError):
        save(lab, Summary(200, 8 * 10**9, 1, False, 0))
    assert lab.revoked and lab.mind.chronicle == before
    assert old == lab.owner.current and old.data == lab.mind.pack()
    assert Mind.recover(lab.owner).chronicle == before
