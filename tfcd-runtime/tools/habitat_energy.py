"""CPU package readings for the bounded choice and feedback loop, with exact parity."""

import argparse
import base64
import hashlib
import json
import struct
import time
from pathlib import Path

import host_energy as host
import paired_meter as paired
from host_energy import check

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"
METHOD = RESEARCH / "HABITAT_ENERGY_PROTOCOL.md"
INPUT = RESEARCH / "evidence/habitat.json"
MANIFEST = RESEARCH / "evidence/habitat-input.json"
SEEDS = range(200, 220)
VISITS = 160
N = VISITS * len(SEEDS)
ENGINES = ("dense", "active")
PERIOD = 40_000_000


def binary(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def fingerprint(value):
    return hashlib.sha256(binary(value)).hexdigest()


def expectation(source):
    kept = {}
    for name in ENGINES:
        rows = [[*r[:13], r[15]] for s in SEEDS for r in source["results"]["log"][str(s)][name]]
        check(len(rows) == N, "incomplete reference")
        kept[name] = dict(
            trace=fingerprint(rows),
            choices=fingerprint([[*r[:11], r[-1]] for r in rows]),
            examined=sum(r[11] for r in rows),
            dense=sum(r[12] for r in rows),
        )
    check(kept["active"]["choices"] == kept["dense"]["choices"], "different choices")
    return kept


def settings(mode):
    check(mode in ("batch", "pace"), "invalid rate")
    files = (
        "tools/habitat_energy.py",
        "tools/host_trial.py",
        "tools/habitat_eval.py",
        "src/tfcd/rig.py",
        "src/tfcd/probes.py",
        "src/tfcd/camp.py",
        "src/tfcd/habitat.py",
        "src/tfcd/orchard.py",
        "src/tfcd/invention.py",
        "src/tfcd/comparisons.py",
        "src/tfcd/data/clips.bin",
    )
    return dict(
        task="tfcd.foraging.v1",
        method=host.sha(METHOD),
        input=host.sha(INPUT),
        manifest=host.sha(MANIFEST),
        sources={n: host.sha(ROOT / n) for n in files},
        mode=mode,
        count=N,
        period_ns=PERIOD if mode == "pace" else 0,
        clock="CLOCK_MONOTONIC_RAW",
    )


def inputs():
    import habitat_eval as experiment

    from tfcd.orchard import condition

    sessions = []
    nonce = hashlib.sha256()
    for seed in SEEDS:
        session = []
        for i, (offers, costs, _, _) in enumerate(experiment.feed(seed)):
            secret = condition(seed, i)
            session.append((offers, costs, secret))
            nonce.update(binary([seed, i, [p.pack() for p in offers], costs, secret]))
        sessions.append(session)
    return sessions, nonce.hexdigest()


def make_manifest(source):
    import habitat_eval as experiment

    from tfcd.invention import counts

    # Generate final memories via the original experiment (which includes the
    # additional held question). The metered loop below never sees that question.
    expected = expectation(source)
    _, reading = inputs()
    states = []
    for seed in SEEDS:
        counts.cache_clear()
        rows, _, brain = experiment.exercise(seed, list(experiment.feed(seed)), "active")
        check(rows == source["results"]["log"][str(seed)]["active"], "replay changed")
        states.append(brain.pack())
    return dict(
        schema="tfcd.foraging.inputs.v1",
        method=host.sha(METHOD),
        expected=expected,
        readings=reading,
        states=fingerprint(states),
        physical_authority=False,
    )


def delays(data):
    raw = base64.b64decode(data, validate=True)
    values = struct.unpack(f"<{N}q", raw)
    check(min(values) >= 0, "early observation")
    ranked = sorted(values)
    return dict(
        p50=ranked[(50 * N - 1) // 100],
        p999=ranked[(999 * N - 1) // 1000],
        maximum=ranked[-1],
        late=sum(d > PERIOD for d in values),
    )


def audit(doc):
    mode = doc["mode"]
    metadata = settings(mode)
    manifest = json.loads(MANIFEST.read_bytes())
    check(manifest["expected"] == expectation(json.loads(INPUT.read_bytes())), "different reference")

    def validate(kind, row, elapsed):
        check(
            row["count"] == N
            and row["states"] == manifest["states"]
            and row["readings"] == manifest["readings"]
            and row["results"] == manifest["expected"][kind],
            "incorrect memory or decision",
        )
        check(
            row["misses"] > 0 and row["hits"] >= 0 and row["misses"] <= row["results"]["examined"],
            "unexpected cache activity",
        )
        if mode == "pace":
            check(
                elapsed >= N * PERIOD and row["delays"] == delays(row["delay_i64"]),
                "timing evidence changed",
            )
        else:
            check(row["delays"] is None and not row["delay_i64"], "wrong schedule")

    result = paired.analyse(doc, metadata, ENGINES, validate)
    for name in ENGINES:
        check(
            len(
                {
                    (r["result"]["hits"], r["result"]["misses"])
                    for r in doc["windows"]
                    if r["engine"] == name
                }
            )
            == 1,
            "unequal caches",
        )
    return result


def raw():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


def until(target):
    while (left := target - raw()) > 0:
        time.sleep(left * 1e-9)


def work(jobs, name, period, start):
    from tfcd.camp import replenish
    from tfcd.habitat import INITIAL, RESERVE, SUN, Preference, choose
    from tfcd.invention import counts
    from tfcd.orchard import reward

    results = []
    states = []
    elapsed = []
    hits = misses = 0
    j = 0
    for series in jobs:
        if period:
            until(start + j * period)
        counts.cache_clear()
        brain = Preference()
        level = INITIAL
        for turn, (pairs, costs, kind) in enumerate(series):
            target = start + j * period
            if period:
                until(target)
            rests = 0
            while level < RESERVE:
                rests += 1
                level += SUN
            pick = choose(brain, pairs, costs, level, policy=name)
            p = pairs[pick.option]
            steps = costs[pick.side - 1]
            gain = reward(kind, p, pick.side)
            new = brain.observe(p, pick.side, gain, turn + 1, policy=name)
            after, _ = replenish(level, steps, gain)
            older = brain.recall()
            results.append(
                [
                    pick.option,
                    pick.side,
                    steps,
                    rests,
                    level,
                    gain,
                    after,
                    pick.focus.bit_count(),
                    brain.active.mask.bit_count(),
                    new.active.mask.bit_count(),
                    older.serial if older else 0,
                    pick.examined,
                    pick.dense,
                    int(new.changes > brain.changes),
                ]
            )
            brain = new
            level = after
            j += 1
            if period:
                elapsed.append(raw() - target)
        states.append(brain)
        info = counts.cache_info()
        hits += info.hits
        misses += info.misses
    if period:
        until(start + N * period)
    return results, states, hits, misses, elapsed


def worker(mode):
    import host_trial

    meta = settings(mode)
    manifest = json.loads(MANIFEST.read_bytes())
    jobs, readings = inputs()
    check(readings == manifest["readings"], "changed preparation")
    print(json.dumps(meta), flush=True)
    for i, name in enumerate(paired.sequence(*ENGINES)):
        clocks = host_trial.boundary(i, name)
        rows, states, hits, misses, elapsed = work(jobs, name, meta["period_ns"], clocks[1])
        cpu = time.thread_time_ns() - clocks[2]
        host_trial.stop(clocks)
        record = dict(
            trace=fingerprint(rows),
            choices=fingerprint([[*r[:11], r[-1]] for r in rows]),
            examined=sum(r[11] for r in rows),
            dense=sum(r[12] for r in rows),
        )
        books = fingerprint([s.pack() for s in states])
        check(record == manifest["expected"][name] and books == manifest["states"], "changed decisions")
        delay = base64.b64encode(struct.pack(f"<{len(elapsed)}q", *elapsed)).decode("ascii")
        print(
            json.dumps(
                dict(
                    count=len(rows),
                    readings=readings,
                    results=record,
                    states=books,
                    cpu_ns=cpu,
                    hits=hits,
                    misses=misses,
                    delay_i64=delay,
                    delays=delays(delay) if delay else None,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="kind", required=True)
    freeze = sub.add_parser("manifest")
    freeze.add_argument("target", type=Path)
    sub.add_parser("worker").add_argument("mode", choices=("batch", "pace"))
    measure = sub.add_parser("measure")
    measure.add_argument("mode", choices=("batch", "pace"))
    measure.add_argument("path", type=Path)
    measure.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.kind == "manifest":
        data = make_manifest(json.loads(INPUT.read_bytes()))
        with args.target.open("x", encoding="ascii") as f:
            print(binary(data).decode("ascii"), file=f)
    elif args.kind == "worker":
        worker(args.mode)
    else:
        paired.collect(args.path, args.mode, args.command, settings(args.mode), ENGINES, audit)
