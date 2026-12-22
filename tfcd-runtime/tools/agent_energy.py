"""Measure continuous acceleration reduction, durable learning and the extra simulator work separately."""

import argparse
import json
import lzma
import os
from pathlib import Path

import host_energy as host
import paired_meter as meter
from host_energy import check

ROOT = Path(__file__).resolve().parents[1]
CATALOG = "8e1af12f036f3760644e7a8ab7a9555fb7b38b970b95ee51414d21a0946091d9"
PLANS = {
    "input": ("text", "native"),
    "conversion": ("text", "encoded"),
    "loop": ("prior", "deferred"),
    "save": ("always", "deferred"),
    "learn": ("deferred", "study"),
    "clock": ("prior", "deferred"),
    "fifo": ("always", "deferred"),
}
BITS = ("input", "conversion")
PACE = ("clock", "fifo")
D = 40_000_000


def definition(mode):
    files = [
        "research/AGENT_ENERGY_PROTOCOL.md",
        "research/AGENT_PROTOCOL.md",
        "sensor/src/lib.rs",
        "sensor/Cargo.toml",
        "sensor/build.rs",
        "sensor/tfcd_imu.h",
    ]
    files += [
        "tools/" + k + ".py"
        for k in (
            "agent_energy",
            "agent_bench",
            "agent_offline",
            "agent_stream",
            "cutoff_energy",
            "listen_source",
            "listen_clock",
            "host_trial",
            "motion_trial",
            "observer_recovery",
            "chronicle_eval",
        )
    ]
    files += [
        "src/tfcd/" + k + ".py"
        for k in (
            "agent",
            "imu",
            "movement",
            "field",
            "cutoff",
            "living",
            "motion_stream",
            "life_feed",
            "life_room",
            "journal",
            "intervals",
            "motifs",
            "experience",
            "cross_room",
            "crossing",
            "light_route",
            "circuit_lesson",
            "intake",
            "intervention",
            "continuity",
        )
    ]
    return dict(
        task="tfcd.agent.meter.v1",
        clock="CLOCK_MONOTONIC_RAW",
        core=2,
        mode=mode,
        count=45464 if mode in BITS else 120 if mode in PACE else 8278,
        period=D if mode in PACE else 0,
        catalog=CATALOG,
        files={p: host.sha(ROOT / p) for p in files},
    )


def response(history, count):
    check(len(history) == count, "wrong number of releases")
    previous = None
    late = 0
    values = []
    for a, b in history:
        check(0 <= a <= b and (previous is None or previous <= a + 25 * D), "invalid delivery order")
        previous = b
        late += int(b > D)
        values.append(b)
    values.sort()
    return dict(
        late=late,
        slowest=values[-1],
        p50=values[(len(values) - 1) // 2],
        p99=values[(99 * len(values) - 1) // 100],
    )


def worker(cache, out, mode):
    import agent_bench as bench

    cfg = definition(mode)
    check(
        host.sha(cache / "input.json") == CATALOG and 2 in os.sched_getaffinity(0),
        "changed input or affinity",
    )
    os.sched_setaffinity(0, {2})
    out.mkdir(mode=0o700)
    pace = mode in PACE
    small = mode in BITS
    if small:
        prepared = bench.bits_input(cache, mode)
    else:
        prepared = bench.selected(cache, pace)
        warm = bench.selected(cache, warm=True)
    print(json.dumps(cfg), flush=True)
    for j, kind in enumerate(meter.sequence(*PLANS[mode])):
        if small:
            row = bench.three(kind, j, prepared)
        else:
            bench.warmup(kind, warm)
            row = bench.run(out, j, kind, prepared, pace)
            row["timing"] = response(row["history"], row["count"]) if pace else {}
        print(json.dumps(row), flush=True)
    check(cfg == definition(mode) and os.sched_getaffinity(0) == {2}, "changed worker")


def audit(doc, cache=None, archive=None):
    mode = doc["mode"]
    cfg = definition(mode)
    small = mode in BITS
    pace = mode in PACE
    shared = set()
    unique = {}
    seen = 0
    if cache is not None:
        import agent_bench as bench

        check(host.sha(cache / "input.json") == CATALOG, "wrong catalog")
        if small:
            _, expected, used, early = bench.bits.inputs(cache, False)
        else:
            check(archive, "missing raw records")
            prepared = bench.selected(cache, pace)

    def validate(kind, r, elapsed):
        nonlocal seen
        index = seen
        seen += 1
        count = cfg["count"]
        check(
            r["engine"] == kind
            and r["count"] == count
            and r["size"] > 0
            and 0 < elapsed < 250 * 10**9
            and len(bytes.fromhex(r["native"])) == len(bytes.fromhex(r["output"])) == 32,
            "invalid result",
        )
        # Every arm has deterministic outputs. Exclude clocks from the comparison.
        result = {k: v for k, v in r.items() if k not in ("cpu_ns", "history", "timing")}
        check(unique.setdefault(kind, result) == result, "changed work between windows")
        if small:
            check(
                0 < r["early"] <= 3 * count
                and r["early"] <= 75 * count - r["updates"] <= 23 * r["early"],
                "invalid bit counts",
            )
            shared.add((r["native"], r["output"], r["updates"], r["early"]))
            if cache is not None:
                check(
                    r["output"] == bench.trial.sha(expected)
                    and (r["updates"], r["early"]) == (used, early),
                    "activity changed",
                )
        else:
            check(
                0 < r["changes"] <= r["commits"] <= count
                and count <= r["lines"]
                and r["payload"] > 0
                and r["commits"] <= r["versions"]
                and r["policy"] == sum(r["actions"].values()),
                "incomplete learning",
            )
            check(
                0 <= r["maximum_pending"] <= 11
                and (
                    kind not in ("prior", "always")
                    or (r["commits"] == count and not r["maximum_pending"])
                ),
                "wrong commit policy",
            )
            if kind == "study":
                check(0 < r["policy"] <= 144 and r["actions"].get("run", 0) <= 3, "wrong rehearsal")
            else:
                check(r["policy"] == 0 and r["versions"] == r["commits"], "extra work")
            shared.add((r["native"], r["output"], r["model"], r["changes"]))
            if pace:
                check(
                    r["timing"] == response(r["history"], count)
                    and elapsed >= count * 25 * D
                    and elapsed >= r["history"][-1][-1] + (count * 25 - 1) * D,
                    "bad pace",
                )
            else:
                check(not r["history"] and not r["timing"], "unexpected release")
            if cache is not None:
                folder = Path(archive) / str(index)
                raw = folder / "raw.xz"
                mem = (folder / "state.bin").read_bytes()
                check(
                    host.sha(raw) == r["archive"] and (folder / "private/state").read_bytes() == mem,
                    "changed raw work",
                )
                calc = bench.calculation(kind, prepared, mem, lzma.decompress(raw.read_bytes()))
                check(all(r[k] == v for k, v in calc.items()), "different computation")

    report = meter.analyse(doc, cfg, PLANS[mode], validate)
    check(len(shared) == 1 and len(unique) == 2, "unequal comparison")
    a, b = (unique[k] for k in PLANS[mode])
    if small:
        check(
            a["size"] > b["size"] == 45464 * 700 if mode == "input" else a["size"] == b["size"],
            "input sizes",
        )
    elif mode != "learn":
        # Journal digests include generation and ancestry. Compare the payload.
        check(a["memory"] == b["memory"], "different model or memories")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="job", required=True)
    work = sub.add_parser("worker")
    work.add_argument("cache", type=Path)
    work.add_argument("out", type=Path)
    work.add_argument("mode", choices=PLANS)
    measure = sub.add_parser("measure")
    measure.add_argument("mode", choices=PLANS)
    measure.add_argument("out", type=Path)
    measure.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.job == "worker":
        worker(args.cache, args.out, args.mode)
    else:
        meter.collect(args.out, args.mode, args.command, definition(args.mode), PLANS[args.mode], audit)
