"""Meter TFCDB001 separately from both uncompressed and batched reception."""

import argparse
import json
import lzma
from pathlib import Path

import host_energy as host
import paired_meter as meter
import wire_energy as wire
from host_energy import check

PLANS = {
    "host": ("second", "brief"),
    "local": ("second", "local"),
    "seconds": ("second", "brief"),
    "batch": ("edge", "brief"),
}


def definition(mode):
    cfg = wire.definition("seconds" if mode in ("batch", "seconds") else mode)
    extra = (
        "research/BRIEF_PROTOCOL.md",
        "research/BRIEF_ENERGY_PROTOCOL.md",
        "tools/brief_energy.py",
        "tools/brief_bench.py",
        "tools/brief_reference.py",
        "src/tfcd/brief.py",
        "src/tfcd/brief_receiver.py",
        "brief/src/lib.rs",
        "brief/src/device.rs",
        "brief/emit.c",
        "brief/tfcd_brief.h",
        "brief/Cargo.lock",
        "brief/Cargo.toml",
        "brief/shared/Cargo.toml",
    )
    return {
        **cfg,
        "mode": mode,
        "task": "tfcd.brief.energy.v1",
        "files": {**cfg["files"], **{p: host.sha(wire.RAW / p) for p in extra}},
    }


def base_kind(kind):
    return "edge" if kind == "edge" else "second"


def audit(doc, cache=None, archive=None):
    mode = doc["mode"]
    cfg = definition(mode)
    paced = bool(cfg["period"])
    count = cfg["count"]
    seen = set()
    index = 0
    if cache:
        import brief_bench as job

        check(archive and host.sha(cache / "input.json") == cfg["catalog"], "missing sources")
        materials = job.prepared(cache, pace=paced)

    def inspect(kind, r, elapsed):
        nonlocal index
        source = r["source"]
        check(
            r["engine"] == kind
            and r["count"] == count == sum(source["lengths"])
            and len(source["lengths"])
            == len(source["raw"])
            == len(source["wire"])
            == len(source["brief"])
            == 3
            and r["size"] == source["raw_bytes"] == 700 * count + 24
            and source["brief_bytes"] == 6 * count + 3 * (8 + 8 + 19)
            and source["packet_bytes"] == 13 * count + 40 * source["batches"] + 24
            and r["commits"] <= source["batches"] <= r["commits"] + 3
            and 0 < r["changes"] <= r["commits"] <= count
            and 0 <= r["maximum_pending"] < 12
            and r["lines"] >= count
            and 0 <= r["policy"] == sum(r["actions"].values()) <= 144
            and 0 <= r["child_ns"] <= elapsed + 20_000_000
            and (r["child_ns"] > 0) == (kind == "local"),
            "different study population",
        )
        if paced:
            stats = r["timing"]
            history = r["history"]
            releases = wire.schedule(base_kind(kind), history)
            check(
                120 * wire.PERIOD <= elapsed < 250 * wire.PERIOD
                and history[-1][-1] <= elapsed
                and wire.metrics(history).items() <= stats.items()
                and stats["wakes"] > 0
                and 0 < stats["elapsed"] <= elapsed
                and stats["adjusted"] > 0
                and stats["releases"] == len(releases)
                and stats["groups"]["changes"]["count"] == r["changes"]
                and stats["groups"]["segments"]["count"] == 3
                and (kind == "edge" or (stats["lag"] == 0 and len(releases) == 120)),
                "incorrect scheduling",
            )
        else:
            check(r["history"] == [] and r["timing"] == {}, "unexpected timing")
        volatile = {"engine", "cpu_ns", "child_ns", "history", "timing", "waits"}
        seen.add(json.dumps({k: v for k, v in r.items() if k not in volatile}, sort_keys=True))
        if cache:
            folder = archive / str(index)
            packed = folder / "raw.xz"
            wait = folder / "wait.json"
            state = (folder / "state.bin").read_bytes()
            check(
                host.sha(packed) == r["archive"]
                and host.sha(wait) == r["waits"]
                and state == (folder / "private/state").read_bytes()
                and job.layout(materials) == source,
                "missing traces",
            )
            raw = lzma.decompress(packed.read_bytes())
            result = job.b.calculation("study", materials[0], state, raw)
            check(all(r[k] == v for k, v in result.items()), "incorrect learned state")
            calls = json.loads(wait.read_bytes())
            if paced:
                observed = [v for line in raw.splitlines() if "second" in (v := json.loads(line))]
                check(
                    r["timing"] == wire.timing(base_kind(kind), r["history"], calls)
                    and [q[:3] for q in r["history"]]
                    == [[v["second"], bool(v["segment"]), bool(v["confirmed"])] for v in observed],
                    "time and receipt disagreement",
                )
            else:
                check(not calls, "unexpected idle time")
        index += 1

    result = meter.analyse(doc, cfg, PLANS[mode], inspect)
    check(len(seen) == 1 and index == 8, "inconsistent responses or state")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    worker = sub.add_parser("worker")
    worker.add_argument("cache", type=Path)
    worker.add_argument("out", type=Path)
    worker.add_argument("mode", choices=PLANS)
    meter_args = sub.add_parser("measure")
    meter_args.add_argument("mode", choices=PLANS)
    meter_args.add_argument("path", type=Path)
    meter_args.add_argument("cmd", nargs=argparse.REMAINDER)
    a = parser.parse_args()
    if a.task == "worker":
        import brief_bench

        brief_bench.worker(a.cache, a.out, a.mode)
    else:
        meter.collect(a.path, a.mode, a.cmd, definition(a.mode), PLANS[a.mode], audit)
