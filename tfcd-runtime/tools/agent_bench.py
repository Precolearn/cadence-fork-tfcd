"""Guest side. The clock includes reduction, the live model, trial actions, journal and responses."""

import io
import json
import lzma
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import agent_stream as trial
import cutoff_energy as bits
import host_trial as timer
import listen_source as source
import numpy as np
from agent_offline import draws
from chronicle_eval import canonical
from host_energy import check
from motion_trial import wait
from observer_recovery import encoded

from tfcd import agent, imu
from tfcd.artifacts import HOME, digest
from tfcd.journal import Record, initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.life_feed import Reader
from tfcd.motion_stream import decode

D = 40_000_000
COLS = (
    "at_ns",
    "second",
    "mask",
    "segment",
    "discarded",
    "stable",
    "changes",
    "confirmed",
    "predict",
    "order",
)


def bits_input(cache, mode):
    x, expected, used, earlier = bits.inputs(cache, False)
    lines = list(bits.packets(x))
    wire = None
    if mode == "input":
        raw = trial.independent(x, 0, np.frombuffer(expected, dtype="u1"))
        wire = [raw[p : p + 28] for p in range(8, len(raw), 28)]
    return lines, wire, expected, used, earlier


def reduce_bits(kind, lines, wire, buf):
    n = 0
    if kind == "text":
        parser = bits.window("early")
        for line in lines:
            mask, _ = parser.append(decode(line))
            if mask is not None:
                buf[n] = mask
                n += 1
        return n, parser.checked, parser.early
    native = imu.Window()
    used = early = 0
    if kind == "encoded":
        encoder = imu.Encoder()
        wire = (encoder.encode(t) for t in lines)
    for block in wire:
        row = native.feed(block)
        used += row.additions
        early += row.early
        if row.mask != imu.PENDING:
            buf[n] = row.mask
            n += 1
    return n, used, early


def three(kind, index, prepared):
    lines, wire, expected, used, early = prepared
    warm = bytearray([255]) * 20
    reduce_bits(kind, lines[:500], wire[:500] if wire else None, warm)
    check(warm == expected[:20], "bad warmup")
    result = bytearray([255]) * len(expected)
    begin = timer.boundary(index, kind)
    counts = reduce_bits(kind, lines, wire, result)
    cpu = time.thread_time_ns() - begin[2]
    timer.stop(begin)
    check(result == expected and counts == (len(expected), used, early), "unexpected bits")
    return dict(
        engine=kind,
        count=len(result),
        cpu_ns=cpu,
        output=trial.sha(result),
        updates=used,
        early=early,
        size=len(result) * 700 if kind == "native" else sum(map(len, lines)),
        native=digest(HOME / "libtfcd_imu.so"),
    )


def selected(cache, pace=False, warm=False):
    catalog = source.source(cache)
    result = []
    for _k, base, masks, x in trial.clock.subjects("first", cache, catalog):
        check(not np.any(masks == 255), "unexpected gap")
        n = 4 if warm else 40 if pace else len(masks)
        lo = 0 if warm else (len(masks) - n) // 2
        m = masks[lo : lo + n]
        v = x[lo : lo + n]
        actual, calc = source.measure(v)
        check(np.array_equal(actual, m), "false activity")
        raw = b"".join(trial.clock.packets(v, base + lo, m))
        packet = trial.independent(v, base + lo, m)
        result.append((raw, packet, m.tobytes(), calc, base + lo))
        if warm:
            break
    return result


class Schedule:
    """Model a byte source which can deliver 25 samples at once, or one JSON line per tick."""

    def __init__(self, pace):
        self.pace = pace
        self.origin = 0
        self.n = self.seen = 0
        self.latency = []
        self.when = None
        self.out = io.BytesIO()

    def release(self, amount):
        self.n += amount
        if self.pace:
            due = self.origin + (self.n - 1) * D
            wait(due)
            if self.n % 25 == 0:
                self.when = timer.raw() - due

    def send(self, line):
        self.out.write(encoded(line))
        if "second" in line:
            self.seen += 1
            if self.pace:
                now = timer.raw() - (self.origin + (self.seen * 25 - 1) * D)
                check(self.when is not None and self.n == self.seen * 25, "missing entry")
                self.latency.append([self.when, now])
                self.when = None


class Group(io.BytesIO):
    def __init__(self, raw, schedule):
        super().__init__(raw)
        self.schedule = schedule

    def read(self, n=-1):
        if self.tell() and self.tell() < len(self.getbuffer()):
            check(n == 700, "unexpected alignment")
            self.schedule.release(25)
        return super().read(n)


def execute(lab, kind, prepared, schedule):
    for plain, packed, _, _, _ in prepared:
        if kind == "prior":
            reader = Reader(lab)
            for line in io.BytesIO(plain):
                schedule.release(1)
                answer = reader.append(line)
                if answer is not None:
                    schedule.send(answer)
        else:
            agent.serve(
                lab,
                Group(packed, schedule),
                packed=True,
                sink=schedule.send,
                interval=1 if kind == "always" else 12,
                practice=48 if kind == "study" else 0,
            )
    if schedule.pace:
        wait(schedule.origin + schedule.n * D)


def warmup(kind, prepared):
    with TemporaryDirectory() as folder:
        p = Path(folder) / "warm"
        initialize(p)
        with journal(p) as j, draws():
            execute(Lab(j, 200), kind, prepared, Schedule(False))


def calculation(kind, prepared, state, raw):
    from types import SimpleNamespace

    record = Record.decode(state)
    mind = Mind.recover(SimpleNamespace(current=record))
    data = mind.living
    lines = raw.splitlines()
    count = confirmed = commits = extra = 0
    clocks = []
    tally = Counter()
    peak = 0
    replies = iter(lines)

    def read():
        row = json.loads(next(replies))
        check(not row["physical_authority"], "unexpected effect")
        return row

    saved = -1
    for _, _, expected, work, base in prepared:
        if kind == "prior":
            sample = [read() for _ in expected]
            commits += len(sample)
        else:
            first = read()
            check(
                first["kind"] == "start"
                and first["through"] == saved
                and first["interval"] == (1 if kind == "always" else 12)
                and first["practice"] == (48 if kind == "study" else 0),
                "new cursor",
            )
            sample = []
            paid = steps = 0
            while True:
                obj = read()
                if obj["kind"] == "end":
                    check(
                        obj["commits"] == paid
                        and obj["seconds"] == len(expected)
                        and obj["steps"] == steps
                        and obj["additions"] == work["used"]
                        and obj["early"] == work["earlier"]
                        and obj["incomplete"] == obj["discarded"] == 0,
                        "different completed work",
                    )
                    break
                if obj["kind"] == "policy":
                    steps += 1
                    tally[obj["event"]["action"]] += 1
                    check(
                        kind == "study" and obj["step"] == steps and steps <= 48, "unauthorized rehearsal"
                    )
                    continue
                if obj["kind"] == "durable":
                    paid += 1
                if "second" in obj:
                    sample.append(obj)
                    peak = max(peak, obj["uncommitted"])
                    check(
                        0 <= obj["uncommitted"] < first["interval"]
                        and (not obj["confirmed"] or not obj["uncommitted"]),
                        "bad pending state",
                    )
            commits += paid
            extra += steps
        for i, (r, mask) in enumerate(zip(sample, expected, strict=True)):
            count += 1
            saved = (base + i) * 10**9 + 24 * D
            check(
                r["second"] == count
                and r["mask"] == mask
                and r["at_ns"] == saved
                and r["segment"] == (i == 0)
                and r["discarded"] == 0,
                "wrong observation",
            )
            confirmed += int(bool(r["confirmed"]))
            clocks.append([r[k] for k in COLS])
    check(
        next(replies, None) is None
        and data.study.cursor == count
        and data.changes == confirmed
        and data.through == saved
        and data.study.kind == "live"
        and mind.pack() == record.data,
        "incorrect journal",
    )
    return dict(
        count=count,
        output=trial.sha(canonical(clocks).encode()),
        model=trial.sha(canonical(data.study.pack()).encode()),
        final=record.digest,
        memory=trial.sha(record.data),
        detail=trial.sha(raw),
        lines=len(lines),
        payload=len(raw),
        maximum_pending=peak,
        commits=commits,
        changes=confirmed,
        policy=extra,
        actions=dict(tally),
        versions=record.generation,
        size=sum(len(item[0 if kind == "prior" else 1]) for item in prepared),
    )


def run(folder, index, kind, prepared, pace):
    root = folder / str(index)
    root.mkdir(mode=0o700)
    p = root / "private"
    initialize(p)
    with journal(p) as owner, draws():
        lab = Lab(owner, 200)
        schedule = Schedule(pace)
        begin = timer.boundary(index, kind)
        schedule.origin = begin[1]
        execute(lab, kind, prepared, schedule)
        cpu = time.thread_time_ns() - begin[2]
        timer.stop(begin)
        state = owner.current.encode()
    check(state == (p / "state").read_bytes(), "uncommitted end state")
    (root / "state.bin").write_bytes(state)
    output = schedule.out.getvalue()
    path = root / "raw.xz"
    path.write_bytes(lzma.compress(output, preset=0))
    result = calculation(kind, prepared, state, output)
    return dict(
        engine=kind,
        cpu_ns=cpu,
        history=schedule.latency,
        archive=digest(path),
        native=digest(HOME / "libtfcd_imu.so"),
        **result,
    )
