"""Run a real 25 Hz DSADS teaching day. Never opens a physical device."""

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from continuous_eval import schedule
from field_eval import LABELS, SHA, episode
from response_eval import MOVES, teach_lab
from stream_eval import signals

from tfcd.artifacts import digest
from tfcd.background import CAPACITY, MAX_WAIT, Background
from tfcd.field import BATCH
from tfcd.field_stream import FieldStream
from tfcd.journal import Record, initialize, journal
from tfcd.lab import Lab
from tfcd.response import Listener
from tfcd.trace import ensure
from tfcd.watch import Watch

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "research/PACED_PROTOCOL.md"
NORMAL = 40_000_000
PILOT = 1_000_000
SEED = 73699
CONTROL = ROOT / "research/evidence/watch.json"


def raw():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


def until(target):
    while (left := target - raw()) > 0:
        time.sleep(left / 1e9)
    return raw()


def encode_file(path, record):
    with path.open("x", encoding="utf8") as f:
        print(
            json.dumps(
                record, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
            ),
            file=f,
        )


def summary(data, period):
    ensure(
        data.dtype == "<u8" and data.ndim == 2 and data.shape[1] == 2 and len(data) > 0, "bad timing data"
    )
    ensure(
        np.all(data[:, 0] <= data[:, 1]) and np.all(data[1:, 0] + period >= data[:-1, 1]),
        "bad timing order",
    )
    n = len(data)
    ordered = np.sort(data, axis=0)

    def row(j):
        return dict(
            p50=int(ordered[(n - 1) // 2, j]),
            p999=int(ordered[(n * 999 - 1) // 1000, j]),
            maximum=int(ordered[-1, j]),
            late=int((data[:, j] > period).sum()),
        )

    return dict(count=n, enter_ns=row(0), response_ns=row(1))


def clocked(name, path, values, handle, period):
    trace = path / (name + ".bin")
    count = len(values)
    timestamps = np.empty((count, 2), dtype="<u8")
    with trace.open("xb") as f:
        wall = time.time_ns()
        cpu = time.process_time_ns()
        start = raw()
        for i in range(count):
            target = start + i * period
            enter = until(target)
            row = values[i].tolist()
            item = dict(at_ns=i * NORMAL, torso=row[:3], arm=row[3:6], leg=row[6:9])
            handle(item, i)
            done = raw()
            timestamps[i] = (enter - target, done - target)
            if (i + 1) % 1500 == 0 or i + 1 == count:
                lo = (i // 1500) * 1500
                chunk = timestamps[lo : i + 1]
                f.write(chunk.tobytes())
                f.flush()
                print(
                    path.name,
                    name,
                    i + 1,
                    count,
                    raw() - start,
                    int(chunk[:, 1].max()),
                    int((chunk[:, 1] > period).sum()),
                    flush=True,
                )
        end = until(start + count * period)
        elapsed_cpu = time.process_time_ns() - cpu
        elapsed_wall = time.time_ns() - wall
    return dict(
        start_ns=start,
        raw_ns=end - start,
        wall_ns=wall,
        calendar_ns=elapsed_wall,
        cpu_ns=elapsed_cpu,
        max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        timing=summary(timestamps, period),
        sha256=digest(trace),
    )


def teach(p, path, x, period):
    ids = np.concatenate([blocks.reshape(-1) for blocks, *_ in episode(p, 200)])
    ensure(sorted(ids.tolist()) == [i for i in range(1140) if i % 60 < 30], "training partition")
    values = x[ids].reshape(-1, 9)
    h = hashlib.sha256()
    history = []
    with journal(path / "sensors") as disk:
        reader = FieldStream(disk, triple=True, deferred=True)

        def train(item, i):
            msg = reader.accept(item)
            if msg and "question" in msg:
                q = msg["question"]
                clip = q["clip"] - 1
                ensure(i // 125 - BATCH < clip <= i // 125, "bad question")
                chosen = int(ids[clip])
                h.update(chosen.to_bytes(2, "little"))
                answer = reader.accept({"answer": q["token"], "word": LABELS[chosen // 60]})
                history.append([clip, chosen, answer["sha256"]])

        stats = clocked("teach", path, values, train, period)
        ensure(reader.frames == 570 and reader.book.lessons == len(history) == 57, "teacher budget")
        stats.update(
            history=history,
            sensor=disk.current.digest,
            questions=h.hexdigest(),
            size=len(disk.current.encode()),
        )
    return stats


def label(word):
    return -1 if word is None else LABELS.index(word)


def check_signals(codes):
    h = hashlib.sha256()
    for row in codes:
        a = row.copy()
        if not a[4]:
            a[1:4] = [-1] * 3
        h.update(bytes(v + 1 for v in a))
    return h.hexdigest()


def exercise(p, path, x, period, paths, sig):
    offset, _, ids, _ = schedule(p, SEED)
    values = x[ids].reshape(-1, 9)[offset : offset + 569 * 125]
    events = []
    codes = []
    with journal(path / "sensors") as disk, journal(path / "sim") as memory:
        reader = Watch(disk)
        ensure(disk.current.digest == sig, "sensor restart")
        lab = Lab(memory, 200 + p)
        ensure(
            not lab.mind.live
            and all(lab.mind.routines[k].moves() == [MOVES[d] for d in v] for k, v in paths.items()),
            "changed routines",
        )
        listener = Listener(lab, 128)

        def record(reply):
            if not reply["triggered"]:
                ensure(reply["status"] == "unmapped", "simulation limit reached")
                return
            key = reply["word"]
            if reply["moved"]:
                k, d, i, task = lab.mind.responses[-1]
                ensure(
                    k == key and d == sig and i == reply["clip"] and task.source == reply["world"],
                    "wrong memory link",
                )
                ensure(
                    task.moves() == [MOVES[v] for v in paths[k]]
                    and task.path == tuple(reply["executed"]),
                    "wrong path",
                )
            events.append(
                dict(
                    clip=reply["clip"],
                    label=LABELS.index(key),
                    world=reply["world"],
                    status=reply["status"],
                    queue_ns=reply["queue_ns"],
                    work_ns=reply["work_ns"],
                    receipt=reply["sha256"],
                )
            )

        with Background(listener, record).running() as task:

            def process(item, i):
                msg = reader.accept(item)
                if msg:
                    ensure(msg["clip"] * 25 == i + 1, "dropped decisions")
                    task.submit(msg)
                    sites = msg["observations"]
                    codes.append(
                        [
                            label(msg["short"]),
                            *[label(sites.get(k, {}).get("word")) for k in ("torso", "leg", "arm")],
                            msg["feature_calls"],
                            label(msg["candidate"]),
                            label(msg["agreement"]),
                            label(msg["stable"]),
                        ]
                    )

            stats = clocked("test", path, values, process, period)
        ensure(
            reader.digest == disk.current.digest == sig
            and task.accepted == task.processed == len(codes) == 2845,
            "incomplete test",
        )
        stats.update(
            events=events,
            processed=task.processed,
            peak=task.peak,
            wait_ns=task.wait_ns,
            work_ns=task.work_ns,
            decisions=check_signals(codes),
            receipt=memory.current.digest,
            size=len(memory.current.encode()),
        )
    with journal(path / "sim") as memory:
        reopened = Lab(memory, 200 + p)
        retained = reopened.mind.responses
        executed = [e for e in events if e["status"] == "performed"][-24:]
        ensure(
            memory.current.digest == stats["receipt"] and len(retained) == len(executed), "changed record"
        )
        for (key, d, clip, route), event in zip(retained, executed, strict=True):
            ensure(
                label(key) == event["label"]
                and d == sig
                and clip == event["clip"]
                and route.source == event["world"]
                and route.moves() == [MOVES[v] for v in paths[key]],
                "wrong response after restart",
            )
        stats.update(retained=len(retained))
    return stats


def validate(row, base, period, archive=None):
    p = row["person"]
    t = row["teach"]
    test = row["test"]
    ensure(
        p == base["person"]
        and row["paths"] == base["paths"]
        and t["questions"] == base["questions"]
        and t["sensor"] == base["sensor"],
        "different lessons",
    )
    ensure(test["decisions"] == check_signals(base["runs"]["watch"]["codes"]), "changed predictions")
    expected = base["runs"]["watch"]["events"]
    ensure(
        [(e["clip"], e["label"]) for e in test["events"]] == [(e["clip"], e["label"]) for e in expected],
        "different wake",
    )
    ensure(
        test["processed"] == 2845
        and 1 <= test["peak"] <= CAPACITY
        and 0 <= test["wait_ns"] <= MAX_WAIT
        and test["work_ns"] > 0,
        "worker accounting",
    )
    ensure(
        test["retained"] == min(24, sum(e["status"] == "performed" for e in test["events"])), "retention"
    )
    ensure(
        all(
            0 <= e["queue_ns"] <= test["wait_ns"]
            and 0 <= e["work_ns"] <= test["work_ns"]
            and len(e["receipt"]) == 64
            for e in test["events"]
        ),
        "invalid response cost",
    )
    seq = np.concatenate([blocks.reshape(-1) for blocks, *_ in episode(p - 1, 200)])
    h = hashlib.sha256()
    ensure(len(t["history"]) == 57 and t["history"][-1][2] == t["sensor"], "wrong teaching record")
    for i, (clip, selected, sign) in enumerate(t["history"]):
        ensure(clip // BATCH == i and selected == seq[clip] and len(sign) == 64, "bad selection")
        h.update(selected.to_bytes(2, "little"))
    ensure(h.hexdigest() == t["questions"], "teacher digest")
    for name, n in (("teach", 71250), ("test", 71125)):
        data = row[name]
        t0 = data["timing"]
        ensure(
            t0["count"] == n
            and data["raw_ns"] >= n * period
            and data["cpu_ns"] > 0
            and data["calendar_ns"] > 0
            and 0 < data["size"] <= 262144,
            "duration or budget",
        )
        for key in ("enter_ns", "response_ns"):
            r = t0[key]
            ensure(
                0 <= r["late"] <= n
                and 0 <= r["p50"] <= r["p999"] <= r["maximum"]
                and (r["maximum"] > period) == bool(r["late"]),
                "latency report",
            )
        ensure(t0["enter_ns"]["late"] <= t0["response_ns"]["late"], "impossible missed deadlines")
        if archive:
            trace = archive / str(p) / (name + ".bin")
            ensure(
                digest(trace) == data["sha256"] and trace.stat().st_size == n * 16, "changed clock file"
            )
            actual = np.fromfile(trace, dtype="<u8").reshape(-1, 2)
            ensure(t0 == summary(actual, period), "different timestamps")
            state = archive / str(p) / ("sim" if name == "test" else "sensors") / "state"
            ensure(state.stat().st_size == data["size"] and not state.is_symlink(), "wrong journal size")
            saved = Record.decode(state.read_bytes())
            ensure(saved.digest == data.get("receipt", data.get("sensor")), "changed journal")


def aggregate(rows, reference, period, archive=None):
    import continuous_eval

    base = reference["groups"][1]
    ensure(
        base["seed"] == SEED and [r["person"] for r in rows] == list(range(1, len(rows) + 1)),
        "subject order",
    )
    scored = []
    totals = dict(
        samples=0,
        raw_ns=0,
        cpu_ns=0,
        calendar_ns=0,
        late=0,
        late_on_entry=0,
        peak=0,
        maximum_ns=0,
        work_ns=0,
        wait_ns=0,
    )
    previous = 0
    for row, b in zip(rows, base["rows"][: len(rows)], strict=True):
        validate(row, b, period, archive)
        test = row["test"]
        scored.append({**b, "runs": {"watch": {**b["runs"]["watch"], "events": test["events"]}}})
        for name in ("teach", "test"):
            data = row[name]
            ensure(data["start_ns"] >= previous, "overlapping stages")
            previous = data["start_ns"] + data["raw_ns"]
            timing = data["timing"]
            totals["samples"] += timing["count"]
            for k in ("raw_ns", "cpu_ns", "calendar_ns"):
                totals[k] += data[k]
            totals["late"] += timing["response_ns"]["late"]
            totals["late_on_entry"] += timing["enter_ns"]["late"]
            totals["maximum_ns"] = max(totals["maximum_ns"], timing["response_ns"]["maximum"])
        for k in ("peak", "work_ns", "wait_ns"):
            totals[k] = max(totals[k], test[k])
    metrics = continuous_eval.summarize(scored, SEED, ("watch",))["watch"]
    totals["events"] = {
        k: v for k, v in metrics.items() if k not in ("cpu_watch_ns", "cpu_dense_ns", "dense_features")
    }
    return totals


def recheck(report, reference, archive=None, *, pilot=False):
    period = PILOT if pilot else NORMAL
    ensure(
        report["schema"] == "tfcd.paced.v1"
        and report["physical_authority"] is False
        and report["pilot"] is pilot
        and report["period_ns"] == period
        and report["protocol"] == digest(PROTOCOL)
        and report["baseline"] == digest(CONTROL)
        and report["dataset"] == SHA
        and len(report["rows"]) == (1 if pilot else 8),
        "changed pacing conditions",
    )
    if archive:
        for row in report["rows"]:
            folder = archive / str(row["person"])
            ensure(
                json.loads((folder / "result.json").read_bytes()) == row
                and json.loads((folder / "teach.json").read_bytes()) == row["teach"],
                "changed stage receipt",
            )
    ensure(
        aggregate(report["rows"], reference, period, archive) == report["totals"], "changed paced results"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dsads", type=Path)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    ensure(digest(args.dsads) == SHA, "source changed")
    period = PILOT if args.pilot else NORMAL
    args.archive.mkdir(mode=0o700)
    rows = []
    with ZipFile(args.dsads) as z:
        for person in range(1 if args.pilot else 8):
            path = args.archive / str(person + 1)
            path.mkdir(mode=0o700)
            initialize(path / "sensors")
            initialize(path / "sim")
            x = signals(z, person)
            training = teach(person, path, x, period)
            encode_file(path / "teach.json", training)
            paths = {k: list(v) for k, v in teach_lab(person, path / "sim").items()}
            testing = exercise(person, path, x, period, paths, training["sensor"])
            row = dict(person=person + 1, teach=training, paths=paths, test=testing)
            encode_file(path / "result.json", row)
            rows.append(row)
            reference = json.loads(CONTROL.read_bytes())
            totals = aggregate(rows, reference, period, args.archive)
            print("verified", person + 1, totals, flush=True)
    report = dict(
        schema="tfcd.paced.v1",
        dataset=SHA,
        period_ns=period,
        protocol=digest(PROTOCOL),
        baseline=digest(CONTROL),
        pilot=args.pilot,
        physical_authority=False,
        rows=rows,
        totals=totals,
    )
    encode_file(args.archive / "report.json", report)


if __name__ == "__main__":
    main()
