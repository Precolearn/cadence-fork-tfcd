"""Fixed, single-use budget for the minimal-core study. Run the published script to replay."""

import argparse
import gzip
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
from core_ablation_build import HERE, TRIAL, compile_lab, load_engine, play
from core_ablation_plan import (
    DISK,
    FORKS,
    LAB,
    MAX_CPU,
    MAX_DECISIONS,
    MAX_FORKS,
    MAX_ROWS,
    PLAN,
    REGISTER,
    choose,
    data,
    previous,
    schedule,
    stamp,
)
from fault_eval import demand

from tfcd.artifacts import digest

INPUTS = "35bddf3bf3d014179b3fdbdce1b597d7ee6b75ee1250e5d384725e3b489fa539"


def put(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")


def cpu():
    return time.process_time() + sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])


def used(root):
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file())


def bind(folder, evidence):
    """A reservation spans both builds, across retries and changes in names or devices."""
    folder.mkdir(parents=True, exist_ok=True)
    book = folder / "reservation.json"
    if not book.exists():
        put(book, dict(evidence=evidence, opened=time.time()))
    entry = json.loads(book.read_bytes())
    demand(
        entry["evidence"] == evidence and 0 <= time.time() - entry["opened"] < 86400,
        "study contract changed or expired",
    )
    first = folder / "first"
    billed = 0.0
    if first.exists():
        demand((first / "completed.json").is_file(), "incomplete run still consumes its slot")
        billed = json.loads((first / "completed.json").read_bytes())["cpu_seconds"]
        target = folder / "second"
    else:
        target = first
    demand(
        not target.exists() and used(folder) < DISK and 0 <= billed < MAX_CPU, "shared budget exhausted"
    )
    target.mkdir()
    return target, billed, entry["opened"]


def preflight(har):
    evidence = previous()
    cases = data(har)
    demand(stamp(cases) == INPUTS, "unregistered ordering")
    paths = [
        TRIAL,
        *[
            HERE / (stem + ".py")
            for stem in ("core_ablation_build", "core_ablation_plan", "core_ablation_eval")
        ],
    ]
    seal = {p.name: digest(p) for p in paths}
    result = dict(schema=LAB, prior=evidence, inputs=INPUTS, code=seal)
    return cases, result


def produce(har, folder):
    start = cpu()
    cases, contract = preflight(har)
    out, billed, opened = bind(folder, contract)
    # A failed attempt remains on disk and cannot silently free the reservation.
    available = int(MAX_CPU - billed - (cpu() - start))
    demand(available > 1, "insufficient CPU")
    cap = int(time.process_time()) + available
    upper = resource.getrlimit(resource.RLIMIT_CPU)[0]
    cap = cap if upper == resource.RLIM_INFINITY else min(cap, upper)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    path, source = compile_lab(out / "lab")
    run = load_engine(path)
    raw = out / "history.gz"
    n = total = forks = 0
    route = {}
    use_dual = None
    activity = {}
    chain = hashlib.sha256()
    scores = {}
    with (
        raw.open("xb") as tape,
        gzip.GzipFile(filename="", mode="wb", fileobj=tape, mtime=0, compresslevel=3) as sink,
    ):
        for phase, case, arm in schedule(cases):
            if phase and use_dual is None:
                route = {
                    (w, d): [
                        scores[f"{w}/{d}/{i:02}"]["R"] - scores[f"{w}/{d}/{i:02}"]["C"] for i in range(20)
                    ]
                    for w in ("fixed", "flip")
                    for d in (0, 4)
                }
                use_dual = choose(route)
                put(
                    out / "routing.json",
                    {
                        "base": "R" if use_dual else "S",
                        "deltas": {f"{w}/{d}": a for (w, d), a in route.items()},
                    },
                )
            if n % 100 == 0:
                demand(
                    used(folder) < DISK
                    and cpu() - start + billed < MAX_CPU
                    and time.time() - opened < 86400,
                    "resource stop",
                )
            fork = arm == "R" and case.track in FORKS
            demand(n < MAX_ROWS and total + 728 + 252 * fork <= MAX_DECISIONS, "decision ceiling")
            rows, meta, ns = play(
                run,
                arm,
                case.model,
                case.x,
                case.y[:680],
                case.requested,
                case.delay,
                dual=bool(use_dual),
                fork=fork,
            )
            splits = int(np.count_nonzero(meta[:2]))
            demand(splits <= int(fork) * 2, "fork count")
            n += 1
            total += 728 + 126 * splits
            forks += splits
            if phase == 0:
                scores.setdefault(case.name, {})[arm] = int(np.sum(rows[60:680, 0] == case.y[60:680]))
            blob = meta.tobytes() + rows.tobytes()
            chain.update(f"{arm}/{case.name}".encode() + blob)
            sink.write(blob)
            key = f"{arm}/{case.delay}"
            a = activity.setdefault(key, dict(stream_ns=0, max_ns=0, steps=0))
            a["stream_ns"] += int(ns[:680].sum())
            a["max_ns"] = max(a["max_ns"], int(ns[:680].max()))
            a["steps"] += 680
    demand(
        n == MAX_ROWS and forks <= MAX_FORKS and total <= MAX_DECISIONS and stamp(cases) == INPUTS,
        "closing audit",
    )
    demand(previous() == contract["prior"], "preflight changed")
    stats = dict(
        arms=12,
        streams=n,
        forks=forks,
        issued=680 * n,
        hold=48 * n,
        branches=forks * 126,
        decisions=total,
        settle_only=n,
        with_settlement_calls=total + n,
    )
    demand(stats["with_settlement_calls"] <= 1_632_000, "unreported model calls")
    put(
        out / "manifest.json",
        dict(
            schema=LAB,
            plan=PLAN,
            register=REGISTER,
            source=source,
            inputs=INPUTS,
            counts=stats,
            trajectory=chain.hexdigest(),
            routing=digest(out / "routing.json"),
            archive=digest(raw),
        ),
    )
    put(out / "time.json", activity)
    cost = cpu() - start
    size = used(folder)
    demand(size < DISK and billed + cost < MAX_CPU and time.time() - opened < 86400, "resource stop")
    if out.name == "second":
        for item in ("manifest.json", "routing.json", "history.gz"):
            demand(
                digest(out / item) == digest(folder / "first" / item), "reconstruction changed " + item
            )
    put(
        out / "completed.json",
        dict(cpu_seconds=cost, previous_cpu=billed, study_bytes=size, pid=os.getpid()),
    )
    print(out.name, stats, round(cost, 2), size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    produce(args.har, args.folder)
