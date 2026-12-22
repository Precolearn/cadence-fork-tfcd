import io
import json
import random
import subprocess
import sys
from dataclasses import replace

import pytest

from tfcd import imu
from tfcd.agent import Learner, progress, serve
from tfcd.cutoff import ActivityWindow
from tfcd.intake import Summary
from tfcd.journal import _read, initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.life_feed import Reader
from tfcd.living import Life
from tfcd.motion_stream import MAX_LINE

T = 40_000_000


@pytest.fixture
def lab(tmp_path):
    path = tmp_path / "case"
    initialize(path)
    with journal(path) as owner:
        yield Lab(owner, 200)


def row(i, x=0):
    return (json.dumps(dict(at_ns=i * T, torso=[x, 0, 0], arm=[0, 0, 0], leg=[0, 0, 0])) + "\n").encode()


def rec(i, x=0, cut=0):
    return imu.RECORD.pack(T * i, x, *[0] * 8, cut)


def binary(lines):
    target = io.BytesIO()
    imu.encode(io.BytesIO(b"".join(lines)), target)
    return target.getvalue()


class Chunks(io.BytesIO):
    def read(self, n=-1):
        assert 0 < n <= 700
        return super().read(min(n, 23))


def test_encoder_clocks_and_boundaries():
    x = imu.Encoder()
    assert x.encode(b'{"segment":true}') == b""
    assert x.encode(row(0, 0.5 / 128)) == rec(0, cut=1)
    assert x.encode(row(1, -1.5 / 128)) == rec(1, -2)
    for bad in [
        row(1),
        row(-1),
        row(2, 156.0001),
        row(2, True),
        row(2, float("nan")),
        b'{"segment":1}',
        row(2).replace(b"{", b'{"at_ns":1,'),
        row(2) + b" " * MAX_LINE,
    ]:
        with pytest.raises(ValueError):
            x.encode(bad)
        assert x.last == T
    assert x.encode(row(2, -156)) == rec(2, -19968)
    with pytest.raises(ValueError):
        binary([row(1), b'{"segment":true}'])
    for t in (-2, True, 0.0, 2**63):
        for cls in (imu.Window, imu.Encoder):
            with pytest.raises(ValueError):
                cls(t)


def test_rollback_on_packet_fault():
    w = imu.Window()
    assert w.feed(rec(1)).pending == 1
    for data in (
        b"",
        b"?",
        rec(1),
        rec(2) + rec(2),
        rec(2) + rec(3, cut=2),
        rec(2) + rec(3, -19969),
        rec(3) * 25,
        bytearray(rec(2)),
    ):
        with pytest.raises(ValueError):
            w.feed(data)
        assert (w.last, w.pending) == (T, 1)
    prior = w.feed(rec(2, 19968))
    r = w.feed(b"".join(rec(i) for i in range(3, 26)))
    assert r.mask == 1 and prior.mask == imu.PENDING and prior.pending == 2


def test_random_chunk_invariance_and_early_count():
    rng = random.Random(721)
    ref = ActivityWindow()
    w = imu.Window()
    t = 0
    first = True
    done = cuts = read = active = 0
    for _ in range(740):
        n = rng.randint(1, 25 - w.pending)
        wire = []
        discarded = 0
        for _j in range(n):
            t += rng.choice([32, 48, 40, 40, 40, 40, 40, 40]) * 1_000_000
            if rng.randrange(133) == 0:
                t += 50_000_000
            cut = rng.randrange(151) == 0
            axes = [
                rng.randint(-19968, 19968) if rng.randrange(80) == 0 else rng.randrange(-100, 101)
                for _ in range(9)
            ]
            wire.append(imu.RECORD.pack(t, *axes, cut))
            if cut:
                first = True
                discarded += ref.n
                ref.clear()
            before = ref.n
            u = [v / 128 for v in axes]
            mask, gap = ref.append(dict(at_ns=t, torso=u[:3], arm=u[3:6], leg=u[6:]))
            if gap:
                discarded += before
                first = True
        result = w.feed(b"".join(wire))
        assert result.mask == (mask if mask is not None else imu.PENDING)
        assert (result.stamp, result.dropped, result.pending, result.first) == (
            t,
            discarded,
            ref.n,
            first,
        )
        cuts += discarded
        read += result.additions
        active += result.early
        if mask is not None:
            first = False
            done += 1
    assert cuts and done > 100 and (read, active) == (ref.checked, ref.early)


def test_late_error_preserves_prefix_and_retransmission(lab):
    raw = imu.HEADER + b"".join(rec(i) for i in range(100))
    for bad in (b"", b"BAD!!??!", raw[:-1], raw + rec(99), raw + rec(100, 32767)):
        events = []
        with pytest.raises(ValueError):
            serve(lab, Chunks(bad), packed=True, sink=events.append)
        through = progress(lab)["through"]
        assert through in (-1, 49 * T)
        if through >= 0:
            break
    assert events[-1]["kind"] == "seen" and events[-1]["uncommitted"] == 1
    assert progress(lab)["saved"] == 2
    new = Lab(lab.owner, 200)
    assert progress(new) == progress(lab)
    for bad in (rec(49), rec(50, cut=2), rec(50, -19969), rec(51) + b"?"):
        with pytest.raises(ValueError):
            serve(new, Chunks(imu.HEADER + bad), packed=True, sink=events.append)
        assert progress(new) == progress(lab)
    serve(new, Chunks(imu.HEADER + raw[8 + 50 * 28 :]), packed=True, sink=events.append)
    assert events[-2]["reason"] == "eof" and events[-1]["through"] == 99 * T
    assert events[-1]["saved"] == 4 and events[-1]["seconds"] == 2


def test_confirmation_and_commits_exact(lab):
    docs = []
    packets = b"".join(rec(i) for i in range(250))
    serve(lab, io.BytesIO(imu.HEADER + packets), packed=True, interval=3, receipts=True, sink=docs.append)
    assert len([d for d in docs if d["kind"] == "partial"]) == 240
    assert [(d["reason"], d["saved"]) for d in docs if d["kind"] == "durable"] == [
        ("segment", 1),
        ("confirmed", 2),
        ("interval", 5),
        ("interval", 8),
        ("eof", 10),
    ]
    for d in docs:
        assert not d["physical_authority"]
        if d["kind"] in ("seen", "durable", "partial"):
            assert d["through"] == (d["saved"] * 25 - 1) * T if d["saved"] else d["through"] == -1
            if d["kind"] == "seen":
                assert 0 < d["second"] - d["saved"] < 3 and not d["confirmed"]


@pytest.mark.parametrize(("packed", "interval"), [(False, 1), (True, 1), (False, 12), (True, 60)])
def test_equal_to_every_second_sync_with_segments(tmp_path, lab, packed, interval):
    p = tmp_path / "level"
    initialize(p)
    lines = []
    for i in range(25 * 65 + 13):
        if i in (0, 17, 581, 582):
            lines.append(b'{"segment":true}\n')
        lines.append(row(i if i < 131 else i + 4, (8 if (i // 50) % 3 and i % 2 else 0)))

    def enable(a):
        a.apply(dict(action="chronicle", op="enable", sha256=a.owner.current.digest))

    with journal(p) as owner:
        other = Lab(owner, 200)
        enable(other)
        ref = Reader(other)
        expected = []
        by_second = {}
        for line in lines:
            prior = owner.current
            if (q := ref.append(line)) is not None:
                expected.append(q)
                assert owner.current.parent == bytes.fromhex(prior.digest)
                assert _read(owner._fd) == owner.current
                by_second[q["second"]] = owner.current
        payload = other.mind.pack()
    enable(lab)
    report = []
    last = lab.owner.current

    def check(d):
        nonlocal last
        now = lab.owner.current
        if d["kind"] == "durable":
            base = by_second[d["saved"]]
            assert now.parent == bytes.fromhex(last.digest)
            assert now.tick == base.tick and now.data == base.data
            assert _read(lab.owner._fd) == now
            assert now.digest == d["sha256"]
            last = now
        else:
            assert last == now
        report.append(d)

    serve(
        lab,
        Chunks(binary(lines) if packed else b"".join(lines)),
        packed=packed,
        interval=interval,
        sink=check,
    )
    assert lab.mind.pack() == payload == lab.owner.current.data
    assert Mind.recover(lab.owner).pack() == payload
    data = [d for d in report if "second" in d]
    assert len(data) == len(expected) > 60
    for r, base in zip(data, expected, strict=True):
        for k in base.keys() - {"sha256", "tick", "revision"}:
            assert r[k] == base[k]
        if interval == 1:
            assert r["sha256"] == base["sha256"]
        assert r["uncommitted"] < interval
    end = report[-1]
    assert end["discarded"] + end["incomplete"] + 25 * end["seconds"] == end["frames"]
    assert end["commits"] == len(expected) if interval == 1 else end["commits"] < len(expected)
    assert end["steps"] == 0


def test_reject_implicit_public_and_over_budget(lab):
    for interval, limit in [(0, 0), (True, 0), (61, 0), (1, 129), (1, -1), (1, True)]:
        with pytest.raises(ValueError):
            Learner(lab, lambda r: None, interval, limit)
    lab.mind = replace(lab.mind, living=Life.create())
    with pytest.raises(ValueError):
        serve(lab, io.BytesIO(), sink=lambda _: None)


def test_unsynced_never_modifies_shared_memory(lab, monkeypatch):
    items = []
    actor = Learner(lab, items.append, 12, 0)

    def item(i, b=0):
        return Summary(25 * i, i * 10**9, b, i == 1, 0)

    for i in range(1, 5):
        actor.observe(item(i))
    before = lab.mind.pack()
    actor.observe(item(5, 2))
    assert actor.dirty == 3 and before == lab.mind.pack()

    def reject(*args):
        raise OSError("simulated")

    monkeypatch.setattr(lab.owner, "publish", reject)
    with pytest.raises(OSError):
        actor.observe(item(6, 2))
    assert before == lab.mind.pack() == lab.owner.current.data and lab.revoked
    assert items[-1]["second"] == 5 and items[-1]["through"] == 2 * 10**9
    with pytest.raises(RuntimeError):
        progress(lab)


def test_no_interleaving_before_a_pattern(lab):
    events = []
    serve(
        lab,
        io.BytesIO(b"".join(row(i) for i in range(100)) + b'{"segment":true}'),
        receipts=True,
        practice=48,
        sink=events.append,
    )
    assert events[-1]["steps"] == 0 and events[-1]["trailing_cut"] and events[-2]["reason"] == "eof"
    assert events[-3]["kind"] == "marker"
    assert lab.mind.fieldbook is None and not lab.mind.writing.lessons


def alternating(n):
    return imu.HEADER + b"".join(rec(i, 1000 if i // 50 % 2 and i % 2 else 0) for i in range(n * 25))


def test_practice_same_personal_store_learns_and_can_reload(lab):
    events = []
    serve(lab, Chunks(alternating(108)), packed=True, practice=48, sink=events.append)
    choices = [d for d in events if d["kind"] == "policy"]
    operations = [d["event"]["action"] for d in choices]
    assert operations[-1] == "run" and {"lesson", "sense", "identify"} <= set(operations)
    assert choices[-1]["event"]["stop"] and events[-1]["steps"] == len(choices) < 48
    assert lab.mind.living.study.kind == "live" and list(lab.mind.living.streams) == ["live"]
    assert lab.mind.living.study.cursor == 108 and lab.mind.living.through == 2699 * T
    assert all(not d["physical_authority"] for d in events)
    assert all(e["through"] == e["at_ns"] for e in events if e["kind"] == "durable" and "at_ns" in e)
    answer = Lab(lab.owner, 200).reply("自主 上次")["text"]
    assert "符合預測" in answer and "兩次" in answer


def test_limit_rehearsal_even_after_input(lab):
    events = []
    serve(lab, Chunks(alternating(108)), packed=True, practice=3, sink=events.append)
    assert events[-1]["steps"] == 3
    prior = progress(lab)
    serve(lab, Chunks(imu.HEADER), packed=True, practice=128, sink=events.append)
    assert events[-1]["steps"] == 0 and progress(lab) == prior


def test_cli_works_and_reports_resume_point(tmp_path):
    cmd = [sys.executable, "-m", "tfcd.agent"]
    p = tmp_path / "fixed"
    target = [*cmd, "--store", str(p)]

    def execute(cmd, data=b"", rc=0):
        res = subprocess.run(cmd, input=data, capture_output=True, timeout=12)
        assert res.returncode == rc, res.stderr
        return res.stdout

    execute([*target, "--status"], rc=2)
    assert not p.exists()
    lines = [row(i) for i in range(125)]
    packed = execute([*cmd, "--encode"], b"".join(lines))
    assert packed == binary(lines)
    out = execute([*target, "--packed"], packed)
    assert json.loads(out.splitlines()[-1])["saved"] == 5
    execute([*target, "--packed"], packed, 2)
    ack = json.loads(execute([*target, "--status"]))
    assert ack["through"] == 124 * T and ack["saved"] == 5
    for option in (["--interval", "61"], ["--practice", "-1"], ["--encode"], ["--status", "--receipts"]):
        execute([*target, *option], rc=2)
