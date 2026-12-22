"""Separate receipt, acceptance, teaching, durable commit and simulator dispatch on real time lines."""

import argparse
import gc
import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import paced_eval as pace
from continuous_eval import schedule
from field_eval import LABELS, SHA, episode
from response_eval import study_memory
from stream_eval import signals

from tfcd.artifacts import digest
from tfcd.background import Background
from tfcd.field_stream import FieldStream
from tfcd.ingest import CAPACITY, MAX_WAIT_NS, Ingress, Packet, raw
from tfcd.journal import Record, initialize, journal
from tfcd.lab import Lab
from tfcd.response import Listener
from tfcd.trace import ensure
from tfcd.watch import Watch

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "research/STAGED_PROTOCOL.md"
PHASES = ("inline", "queued", "watch")
PILOT_N = 3750
INTERVAL = 5_000_000
SAMPLES = (71250, 71250, 71125)
FIELDS = ("enter", "ready", "returned", "begin", "decode", "observe", "handled", "cpu")
MARKS = ("answer", "publish", "partial", "written", "file_sync", "rename", "directory_sync", "published")


def ranked(x, period):
    values = np.sort(x)
    n = len(values)
    ensure(n and values[0] >= 0, "negative stage duration")
    return dict(
        n=n,
        p50=int(values[(n - 1) // 2]),
        p999=int(values[(n * 999 - 1) // 1000]),
        maximum=int(values[-1]),
        late=int((values > period).sum()),
    )


def slices(data, answers, collectors, mode, period, start):
    ensure(data.dtype == "<u8" and data.ndim == 2 and data.shape[1] == len(FIELDS), "stage format")
    enter, ready, back, begin, decode, observe, handled, cpu = data.T.astype(np.int64)
    for a, b in (
        (enter, ready),
        (ready, back),
        (ready, begin),
        (begin, decode),
        (decode, observe),
        (observe, handled),
    ):
        ensure(np.all((a >= 0) & (a <= b)), "stage order")
    ensure(
        np.all(enter[1:] + period >= back[:-1]) and np.all(begin[1:] + period >= handled[:-1]),
        "time reversal",
    )
    if mode != "queued":
        ensure(np.all(back >= handled), "synchronous return order")
    n = len(enter)
    end = np.maximum(handled, back)
    focus = (55671 if mode == "watch" else 20000) - 1
    at = np.arange(n) * period
    spikes = np.flatnonzero(end > period).tolist()
    points = []
    for i in sorted(set(spikes + ([focus] if focus < n else []))):
        left = start + int(at[i] + enter[i])
        right = start + int(at[i] + end[i])
        points.append(
            dict(
                sample=i + 1,
                **{k: int(v) for k, v in zip(FIELDS, data[i], strict=True)},
                gc_overlap=sum(lo <= right and hi >= left for _, lo, hi in collectors),
            )
        )
    summaries = {
        "entry": enter,
        "foreground": back,
        "finish": end,
        "prepare": ready - enter,
        "dispatch": begin - ready,
        "decode": decode - begin,
        "sense": observe - decode,
        "tail": handled - observe,
        "consumer": handled - begin,
        "thread_cpu": cpu,
    }
    if answers:
        indices = np.arange(1249, n, 1250)
        times = np.asarray([a["times"] for a in answers], dtype=np.int64)
        ensure(
            times.shape == (len(indices), len(MARKS))
            and np.all(times[:, 0] >= observe[indices])
            and np.all(times[:, -1] <= handled[indices])
            and np.all(np.diff(times, axis=1) >= 0),
            "bad storage timeline",
        )
        summaries["lesson_total"] = end[indices]
        summaries["answer_total"] = handled[indices] - observe[indices]
        summaries["store_total"] = times[:, -1] - times[:, 1]
        previous = observe[indices]
        for k, column in zip(MARKS, times.T, strict=True):
            summaries["to_" + k] = column - previous
            previous = column
    return dict(
        stages={k: ranked(v, period) for k, v in summaries.items()},
        points=points,
        longest_index=int(end.argmax() + 1),
        gc_cycles=len(collectors),
    )


class Stopwatch:
    """Instrument existing commit hooks. No alternative storage implementation."""

    def __init__(self, owner):
        self.owner = owner
        self.target = 0
        self.points = []

    @property
    def current(self):
        return self.owner.current

    def mark(self, name):
        stamp = raw() - self.target
        ensure(MARKS[len(self.points)] == name, "missing storage checkpoint")
        self.points.append(stamp)

    def publish(self, tick, data):
        self.mark("publish")
        result = self.owner.publish(tick, data, hook=self.mark)
        self.mark("published")
        return result


def readings(p):
    return np.concatenate([blocks.reshape(-1) for blocks, *_ in episode(p, 200)])


def observer(disk, ids, report):
    clock = Stopwatch(disk)
    reader = FieldStream(clock, triple=True, deferred=True)

    def handle(data, i, target):
        msg = reader.accept(data)
        stamp = raw()
        if msg and "question" in msg:
            q = msg["question"]
            clip = q["clip"] - 1
            ensure(i % 1250 == 1249 and clip // 10 == i // 1250, "bad request time")
            chosen = int(ids[clip])
            clock.target = target
            clock.points = []
            clock.mark("answer")
            result = reader.accept({"answer": q["token"], "word": LABELS[chosen // 60]})
            report["answers"].append(
                dict(clip=clip, chosen=chosen, sha256=result["sha256"], times=clock.points)
            )
        return stamp

    return handle


def monitor(disk, task, codes):
    reader = Watch(disk)

    def handle(data, i, target):
        msg = reader.accept(data)
        stamp = raw()
        if msg:
            ensure(msg["clip"] * 25 == i + 1, "missing second")
            task.submit(msg)
            sites = msg["observations"]
            codes.append(
                [
                    pace.label(msg["short"]),
                    *[pace.label(sites.get(k, {}).get("word")) for k in ("torso", "leg", "arm")],
                    msg["feature_calls"],
                    pace.label(msg["candidate"]),
                    pace.label(msg["agreement"]),
                    pace.label(msg["stable"]),
                ]
            )
        return stamp

    return handle


def timed(mode, folder, values, handle, period, report):
    trace = folder / "stages.bin"
    stamps = np.zeros((len(values), len(FIELDS)), dtype="<u8")

    def consume(packet):
        start_work = raw()
        before = time.thread_time_ns()
        i = packet.index
        target = start + i * period
        data = json.loads(packet.payload)
        decoded = raw()
        observed = handle(data, i, target)
        cpu = time.thread_time_ns() - before
        done = raw()
        stamps[i, 3:] = start_work - target, decoded - target, observed - target, done - target, cpu

    cycles = []
    opened = None

    def collect(phase, info):
        nonlocal opened
        stamp = raw()
        if phase == "start":
            opened = stamp
        elif opened is not None:
            cycles.append([info["generation"], opened, stamp])
            opened = None

    try:
        gc.callbacks.append(collect)
        with ExitStack() as stack:
            inlet = (
                stack.enter_context(Ingress(consume, limit=2048).running()) if mode == "queued" else None
            )
            cpu_start = time.process_time_ns()
            start = raw()
            for i in range(len(values)):
                target = start + i * period
                enter = pace.until(target)
                v = values[i].tolist()
                item = dict(at_ns=i * pace.NORMAL, torso=v[:3], arm=v[3:6], leg=v[6:])
                payload = (json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n").encode()
                if inlet:
                    packet = inlet.post(payload)
                else:
                    packet = Packet(i, raw(), payload)
                    consume(packet)
                returned = raw()
                stamps[i, :3] = enter - target, packet.ready - target, returned - target
                if (i + 1) % 1500 == 0 or i + 1 == len(values):
                    print("beat", mode, i + 1, len(values), raw() - start, flush=True)
            pace.until(start + len(values) * period)
        elapsed = raw() - start
        cpu = time.process_time_ns() - cpu_start
    finally:
        gc.callbacks.remove(collect)
        with trace.open("xb") as f:
            f.write(stamps.tobytes())
    report.update(
        start_ns=start,
        elapsed_ns=elapsed,
        cpu_ns=cpu,
        sha256=digest(trace),
        gc=cycles,
        processed=inlet.completed if inlet else len(values),
        peak=inlet.peak if inlet else 0,
        wait_ns=inlet.max_wait_ns if inlet else 0,
        metrics=slices(stamps, report["answers"], cycles, mode, period, start),
    )


def run(z, mode, path, period, n):
    folder = path / mode
    folder.mkdir(mode=0o700)
    state = folder / "sensor"
    initialize(state)
    testing = mode == "watch"
    p = 2 if testing else 3
    x = signals(z, p)
    row = dict(mode=mode, person=p + 1, answers=[], events=[])
    if testing:
        world = folder / "world"
        initialize(world)
        _, q, s = study_memory(x, p, state, world)
        row["questions"] = q
        offset, _, ids, _ = schedule(p, pace.SEED)
        values = x[ids].reshape(-1, 9)[offset : offset + n]
        codes = []

        def record(out):
            if out["triggered"]:
                row["events"].append([out["clip"], LABELS.index(out["word"]), out["status"]])
            else:
                ensure(out["status"] == "unmapped", "unexpected stop")

        with journal(state) as disk, journal(world) as other:
            ensure(disk.current.digest == s, "restart")
            listener = Listener(Lab(other, 200 + p), 128)
            with Background(listener, record).running() as task:
                timed(mode, folder, values, monitor(disk, task, codes), period, row)
            ensure(task.accepted == task.processed == n // 25, "missing observations")
            row.update(
                decisions=pace.check_signals(codes),
                world=other.current.digest,
                peak_background=task.peak,
                simulation_ns=task.work_ns,
            )
    else:
        ids = readings(p)
        values = x[ids].reshape(-1, 9)[:n]
        with journal(state) as disk:
            timed(mode, folder, values, observer(disk, ids, row), period, row)
            row["questions"] = signature(row["answers"])
            s = disk.current.digest
    with journal(state) as disk:
        ensure(disk.current.digest == s, "missing journal after restart")
        row["sensor"] = s
    return row


def signature(answers):
    h = hashlib.sha256()
    for a in answers:
        h.update(a["chosen"].to_bytes(2, "little"))
    return h.hexdigest()


def check(row, base, mode, n, period, archive, pilot):
    ensure(
        row["processed"] == n
        and row["mode"] == mode
        and row["person"] == base["person"] == (3 if mode == "watch" else 4)
        and row["elapsed_ns"] >= n * period
        and row["cpu_ns"] > 0,
        "incorrect stage",
    )
    if mode == "queued":
        ensure(0 < row["peak"] <= CAPACITY and 0 <= row["wait_ns"] <= MAX_WAIT_NS, "invalid delivery")
    else:
        ensure(row["peak"] == row["wait_ns"] == 0, "unexpected pending samples")
    if mode == "watch" or not pilot:
        ensure(
            row["questions"] == base["questions"] and row["sensor"] == base["sensor"], "changed teaching"
        )
    if mode == "watch":
        target = base["runs"]["watch"]
        ensure(
            not row["answers"] and row["decisions"] == pace.check_signals(target["codes"][: n // 25]),
            "changed predictions",
        )
        wanted = [[e["clip"], e["label"]] for e in target["events"] if e["clip"] <= n // 25]
        ensure([r[:2] for r in row["events"]] == wanted, "changed triggers")
        ensure(
            0 < row["peak_background"] <= pace.CAPACITY and row["simulation_ns"] > 0, "simulation missing"
        )
    else:
        ids = readings(base["person"] - 1)
        answers = row["answers"]
        ensure(
            not row["events"]
            and len(answers) == n // 1250
            and answers[-1]["sha256"] == row["sensor"]
            and signature(answers) == row["questions"],
            "answer order",
        )
        for i, a in enumerate(answers):
            ensure(
                a["clip"] // 10 == i and ids[a["clip"]] == a["chosen"] and len(a["times"]) == 8,
                "wrong group",
            )
    stats = row["metrics"]["stages"]
    ensure(
        all(stats[k]["n"] == n for k in ("entry", "foreground", "finish"))
        and stats["entry"]["late"] <= stats["foreground"]["late"] <= stats["finish"]["late"],
        "invalid late signals",
    )
    ensure(all(0 <= g <= 2 and 0 <= lo <= hi for g, lo, hi in row["gc"]), "invalid GC data")
    if archive:
        folder = archive / mode
        ensure(row == json.loads((folder / "details.json").read_bytes()), "changed stage details")
        trace = folder / "stages.bin"
        ensure(
            digest(trace) == row["sha256"] and trace.stat().st_size == n * 8 * len(FIELDS), "trace format"
        )
        a = np.fromfile(trace, dtype="<u8").reshape(n, len(FIELDS))
        ensure(
            slices(a, row["answers"], row["gc"], mode, period, row["start_ns"]) == row["metrics"],
            "wrong time calculation",
        )
        ensure(
            int(max(a[-1, 2], a[-1, 6])) + (n - 1) * period <= row["elapsed_ns"], "incomplete final item"
        )
        for kind in ["sensor", "world"] if mode == "watch" else ["sensor"]:
            rec = Record.decode((folder / kind / "state").read_bytes())
            ensure(rec.digest == row[kind], "journal mismatch")


def audit(doc, reference, archive=None, *, pilot=False):
    group = reference["groups"][1]
    period = INTERVAL if pilot else pace.NORMAL
    ensure(
        doc["schema"] == "tfcd.staged.v1"
        and doc["dataset"] == SHA
        and doc["protocol"] == digest(PROTOCOL)
        and group["seed"] == pace.SEED
        and doc["reference"] == digest(pace.CONTROL)
        and doc["pilot"] is pilot
        and doc["period_ns"] == period
        and doc["fields"] == list(FIELDS)
        and doc["marks"] == list(MARKS)
        and not doc["physical_authority"]
        and len(doc["rows"]) == 3,
        "changed measurement",
    )
    last = 0
    for row, mode, count in zip(doc["rows"], PHASES, SAMPLES, strict=True):
        n = PILOT_N if pilot else count
        ensure(row["start_ns"] >= last, "overlap")
        check(row, group["rows"][row["person"] - 1], mode, n, period, archive, pilot)
        last = row["start_ns"] + row["elapsed_ns"]
    a, b = doc["rows"][:2]
    ensure(
        [[i[k] for k in ("clip", "chosen", "sha256")] for i in a["answers"]]
        == [[i[k] for k in ("clip", "chosen", "sha256")] for i in b["answers"]],
        "different decisions",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dsads", type=Path)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    ensure(digest(a.dsads) == SHA, "changed DSADS")
    a.archive.mkdir(mode=0o700)
    interval = INTERVAL if a.pilot else pace.NORMAL
    doc = dict(
        schema="tfcd.staged.v1",
        dataset=SHA,
        protocol=digest(PROTOCOL),
        reference=digest(pace.CONTROL),
        physical_authority=False,
        fields=list(FIELDS),
        marks=list(MARKS),
        pilot=a.pilot,
        period_ns=interval,
        rows=[],
    )
    with ZipFile(a.dsads) as z:
        for mode, count in zip(PHASES, SAMPLES, strict=True):
            n = PILOT_N if a.pilot else count
            row = run(z, mode, a.archive, interval, n)
            pace.encode_file(a.archive / mode / "details.json", row)
            ref = json.loads(pace.CONTROL.read_bytes())
            check(row, ref["groups"][1]["rows"][row["person"] - 1], mode, n, interval, a.archive, a.pilot)
            doc["rows"].append(row)
            print(
                "checked",
                mode,
                json.dumps(row["metrics"]["stages"]["finish"], sort_keys=True),
                flush=True,
            )
    audit(doc, ref, a.archive, pilot=a.pilot)
    pace.encode_file(a.archive / "report.json", doc)


if __name__ == "__main__":
    main()
