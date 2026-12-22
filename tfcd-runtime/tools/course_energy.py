"""Compare the electricity for the same orders, including durable writes."""

import argparse
import hashlib
import io
import json
import lzma
import shutil
import time
from pathlib import Path

import host_energy as host
import paired_meter as meter
from host_energy import check

ROOT = Path(__file__).resolve().parents[1]
CLOCKS = {"batch": 0, "pace": 4_000_000_000}
ENGINES = ("A", "C")
SEEDS = range(42000, 42012)
ORDERS = 30


def contract(mode):
    inputs = (
        "induction",
        "worlds",
        "intervention",
        "continuity",
        "journal",
        "materials",
        "recipes",
        "relations",
        "seasons",
        "workrooms",
        "workshop",
        "stations",
    )
    paths = [
        "tools/course_energy.py",
        "tools/station_trace.py",
        "tools/course_eval.py",
        "tools/host_trial.py",
        "research/COURSE_PROTOCOL.md",
        "research/COURSE_ENERGY_PROTOCOL.md",
        *(f"src/tfcd/{k}.py" for k in inputs),
    ]
    return dict(
        task="tfcd.orders.meter.v1",
        mode=mode,
        period=CLOCKS[mode],
        seeds=list(SEEDS),
        orders=ORDERS,
        clock="CLOCK_MONOTONIC_RAW",
        sources={p: host.sha(ROOT / p) for p in paths},
    )


def signature(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def summary(log, period, engine, elapsed):
    done = 0
    previous = 0
    late = 0
    total = dict(orientation=0, walk=0, writes=0, durable=0, turns=0, inspections=0)
    longest = 0
    orders = []
    for i, (seed, job) in enumerate(zip(SEEDS, log, strict=True)):
        row = job["run"]
        s = row["summary"]
        a, b = job["interval"]
        check(max(previous, i * period) <= a < b <= elapsed, "configuration overlap")
        late += int(bool(period and b > (i + 1) * period))
        previous = a
        for start, end in job["steps"]:
            check(previous <= start < end <= b, "decision timestamps")
            previous = end
            longest = max(longest, end - start)
        previous = b
        check(
            seed == row["seed"]
            and row["mode"] == engine
            and len(job["steps"]) == s["decisions"] == s["turns"] + s["incomplete"] <= 1600,
            "configuration changed",
        )
        check(
            s["tasks"] == ORDERS
            and sorted(s["delivered"].values()) == [10] * 3
            and not row["wrong"]
            and row["hypothetical"] == {"correct": 192},
            "unmatched work",
        )
        done += s["tasks"]
        orders.append(s["orders"])
        for k in total:
            total[k] += s[k]["total"] if k in ("orientation", "walk") else s[k]
    check(previous <= elapsed and elapsed >= period * len(SEEDS), "missing last period")
    return dict(
        count=done, late=late, slowest=longest, orders=signature(orders), trace=signature(log), **total
    )


def analyse(doc, report=None):
    mode = doc["mode"]
    config = contract(mode)
    first = None
    runtime = None

    def validate(kind, result, elapsed):
        nonlocal first, runtime
        if first is None:
            first = result["orders"]
            runtime = result["runtime"]
        check(
            len(first) == len(result["trace"]) == 64
            and first == result["orders"]
            and runtime == result["runtime"],
            "changed program or ordered goals",
        )
        check(
            result["count"] == ORDERS * len(SEEDS)
            and 0 <= result["late"] <= len(SEEDS)
            and 0 < result["slowest"] <= elapsed
            and result["turns"] <= result["writes"]
            and result["durable"] >= result["writes"] > 0
            and result["orientation"] > 0
            and elapsed >= len(SEEDS) * config["period"],
            "invalid workload",
        )
        if not config["period"]:
            check(result["late"] == 0, "unexpected deadline")

    costs = meter.analyse(doc, config, ENGINES, validate)
    if report is not None:
        check(report["contract"] == config and report["runtime"] == runtime, "different archive")
        for row, entry in zip(doc["windows"], report["windows"], strict=True):
            check(
                row["result"] == entry["result"]
                and row["guest_ns"] == entry["duration"]
                and row["engine"] == entry["engine"],
                "changed meter linkage",
            )
    return costs


def audit(report, archive=None):
    config = contract(report["contract"]["mode"])
    check(config == report["contract"], "changed orders protocol")
    check(
        set(report["runtime"]) == {"src/tfcd/life.py", "src/tfcd/lab.py", "src/tfcd/libtfcd_ans.so"}
        and all(len(v) == 64 for v in report["runtime"].values()),
        "unknown runtime",
    )
    if archive:
        from course_eval import check_run

        check(report == json.loads((archive / "report.json").read_bytes()), "changed workload file")
        for path, digest in report["runtime"].items():
            check(host.sha(archive / Path(path).name) == digest, "changed executable")
    for i, (engine, entry) in enumerate(zip(meter.sequence(*ENGINES), report["windows"], strict=True)):
        result = entry["result"]
        log = entry["trace"]
        duration = entry["duration"]
        expected = summary(log, config["period"], engine, duration)
        check(
            engine == entry["engine"]
            and 0 < result["cpu_ns"] <= duration + 20_000_000
            and result == dict(expected, cpu_ns=result["cpu_ns"], runtime=report["runtime"]),
            "changed course summary",
        )
        if archive:
            for seed, record in zip(SEEDS, log, strict=True):
                d = archive / f"{i}-{seed}"
                check(record["run"] == check_run(d, seed, engine), "incorrect course playback")
                check(
                    [record["interval"], record["steps"]] == json.loads((d / "timing.json").read_bytes()),
                    "changed timestamps",
                )
    check(len({x["result"]["orders"] for x in report["windows"]}) == 1, "orders differ")


def reset():
    from tfcd import materials, recipes, relations, seasons, workrooms

    for fn in [
        recipes.partition,
        workrooms.room,
        seasons.season,
        relations.candidates,
        relations.split_mappings,
        relations.witnesses,
        materials.review,
    ]:
        fn.cache_clear()


def wait_release(when):
    from host_trial import raw

    while (extra := when - raw()) > 0:
        time.sleep(extra / 1e9)


def acquire(folder, seed, engine, clock):
    import course_eval as course
    from host_trial import raw
    from station_trace import Tap

    from tfcd.journal import initialize, journal
    from tfcd.lab import Lab
    from tfcd.stations import active, step

    batch, exact = course.RULES[engine]
    began = raw() - clock
    folder.mkdir(mode=0o700)
    initialize(folder / "agent")
    data = io.BytesIO()
    timeline = []
    rows = []
    with journal(folder / "agent") as writer:
        proxy = Tap(writer)
        lab = Lab(proxy, seed)
        for _ in range(course.LIMIT):
            start = raw()
            event, changes = step(lab, batch=batch, exact=exact)
            m = lab.mind
            ready = m.live if m.live and m.ready(m.live) else None
            rows.append([changes, m.trial_budget, ready])
            proxy.dump(data)
            done = bool(event and active(lab).total == ORDERS)
            timeline.append([start - clock, raw() - clock])
            if done:
                break
    return [began, raw() - clock], timeline, rows, data


def archive_one(folder, seed, engine, bundle):
    from course_eval import check_run

    from tfcd.artifacts import write

    interval, times, rows, data = bundle
    with lzma.open(folder / "commits.xz", "xb", preset=0) as f:
        f.write(data.getbuffer())
    data.close()
    write(folder / "timing.json", [interval, times])
    write(folder / "rows.json", rows)
    return dict(interval=interval, steps=times, run=check_run(folder, seed, engine))


def worker(root, mode):
    from course_eval import GOALS, RULES
    from host_trial import boundary, raw
    from station_trace import runtime

    from tfcd.artifacts import write

    check(GOALS == ORDERS and all(key in RULES for key in ENGINES), "unexpected curriculum")
    root.mkdir(mode=0o700, parents=True)
    config = contract(mode)
    code = runtime()
    report = dict(contract=config, runtime=code, windows=[])
    for path in code:
        shutil.copyfile(ROOT / path, root / Path(path).name)
    print(json.dumps(config), flush=True)
    for i, kind in enumerate(meter.sequence(*ENGINES)):
        period = config["period"]
        jobs = []
        reset()
        adjusted, start, cpu = boundary(i, kind)
        for j, seed in enumerate(SEEDS):
            if period:
                wait_release(start + j * period)
            jobs.append(acquire(root / f"{i}-{seed}", seed, kind, start))
        if period:
            wait_release(start + len(SEEDS) * period)
        effort = time.thread_time_ns() - cpu
        elapsed = raw() - start
        print(
            json.dumps(dict(event="end", guest_ns=elapsed, adjusted_ns=time.monotonic_ns() - adjusted)),
            flush=True,
        )
        check(input().removesuffix("\r") == "audit", "end handshake")
        log = [
            archive_one(root / f"{i}-{seed}", seed, kind, bundle)
            for seed, bundle in zip(SEEDS, jobs, strict=True)
        ]
        result = dict(summary(log, period, kind, elapsed), cpu_ns=effort, runtime=code)
        report["windows"].append(dict(engine=kind, result=result, duration=elapsed, trace=log))
        print(json.dumps(result, allow_nan=False), flush=True)
    check(config == contract(mode) and code == runtime(), "program changed")
    audit(report)
    write(root / "report.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="op", required=True)
    c = sub.add_parser("worker")
    c.add_argument("folder", type=Path)
    c.add_argument("mode", choices=CLOCKS)
    c = sub.add_parser("measure")
    c.add_argument("mode", choices=CLOCKS)
    c.add_argument("output", type=Path)
    c.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.op == "worker":
        worker(args.folder, args.mode)
    else:
        meter.collect(args.output, args.mode, args.command, contract(args.mode), ENGINES, analyse)
