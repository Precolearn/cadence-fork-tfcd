"""Compare the same JSONL readings with and without bounded decimal recognition."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import agent_energy as original
import host_energy as host
import paired_meter as meter
from host_energy import check

PLANS = {
    "direct": ("text", "decimal"),
    "convert": ("encoded", "decimal"),
    "mixed": ("encoded", "decimal"),
    "reordered": ("encoded", "decimal"),
}
STRIDE = {"direct": 0, "convert": 0, "mixed": 4, "reordered": 1}


def definition(mode):
    old = original.definition("conversion")
    paths = [
        "research/DECIMAL_PROTOCOL.md",
        "src/tfcd/decimal_input.py",
        "tools/decimal_energy.py",
        "tools/agent_energy.py",
        "codec/src/lib.rs",
        "codec/Cargo.toml",
        "codec/build.rs",
        "codec/tfcd_decimal.h",
    ]
    return {
        **old,
        "mode": mode,
        "task": "tfcd.decimal.meter.v1",
        "every": STRIDE[mode],
        "files": {**old["files"], **{k: host.sha(original.ROOT / k) for k in paths}},
    }


def rewrite(line):
    a = line.index(b',"torso":')
    b = line.index(b',"arm":')
    c = line.index(b',"leg":')
    return line[:a] + line[b:c] + line[a:b] + line[c:]


def prepare(cache, mode, verify):
    import agent_bench as bench
    import numpy as np

    from tfcd.decimal_input import DecimalEncoder

    x, expected, used, early = bench.bits.inputs(cache, False)
    packets = bench.trial.independent(x, 0, np.frombuffer(expected, dtype="u1"))[8:]
    every = STRIDE[mode]
    size = 0
    frames = []
    raw = hashlib.sha256()
    codec = DecimalEncoder()
    for i, line in enumerate(bench.bits.packets(x), 1):
        alter = every and i % every == 0
        data = rewrite(line) if alter else line
        check(len(data) == len(line), "changed amount of input")
        size += len(data)
        frames.append(data)
        raw.update(data)
        if verify:
            prior = codec.recognized
            value = codec.encode(data)
            check(
                value == packets[28 * (i - 1) : 28 * i] and codec.recognized - prior == int(not alter),
                "incorrect bytes or dispatch",
            )
    n = len(frames)
    check(n == 25 * len(expected) and len(packets) == 28 * n, "frame count")
    return (
        frames,
        expected,
        dict(
            count=len(expected),
            updates=used,
            early=early,
            output=bench.trial.sha(expected),
            input=raw.hexdigest(),
            packed=bench.trial.sha(packets),
            size=size,
            frames=n,
        ),
    )


def parse(engine, lines, result):
    import agent_bench as bench

    if engine != "decimal":
        return (*bench.reduce_bits(engine, lines, None, result), 0, 0)
    from tfcd.decimal_input import DecimalEncoder

    w = bench.imu.Window()
    codec = DecimalEncoder()
    pos = used = early = 0
    wire = (codec.encode(line) for line in lines)
    for packet in wire:
        row = w.feed(packet)
        used += row.additions
        early += row.early
        if row.mask != bench.imu.PENDING:
            result[pos] = row.mask
            pos += 1
    return pos, used, early, codec.recognized, codec.fallback


def worker(cache, mode):
    import host_trial as timer

    from tfcd.artifacts import HOME

    cfg = definition(mode)
    check(
        host.sha(cache / "input.json") == cfg["catalog"] and 2 in os.sched_getaffinity(0),
        "unexpected source or affinity",
    )
    os.sched_setaffinity(0, {2})
    lines, expected, meta = prepare(cache, mode, True)
    libraries = [host.sha(HOME / ("libtfcd_" + k + ".so")) for k in ("decimal", "imu")]
    print(json.dumps(cfg), flush=True)
    for j, engine in enumerate(meter.sequence(*PLANS[mode])):
        warm = bytearray(20)
        parse(engine, lines[:500], warm)
        check(warm == expected[:20], "warmup")
        result = bytearray([255]) * len(expected)
        start = timer.boundary(j, engine)
        k, used, early, recognized, fallback = parse(engine, lines, result)
        cpu = time.thread_time_ns() - start[2]
        timer.stop(start)
        check(
            result == expected and (k, used, early) == (len(expected), meta["updates"], meta["early"]),
            "unmatched outputs",
        )
        print(
            json.dumps(
                dict(
                    engine=engine,
                    cpu_ns=cpu,
                    recognized=recognized,
                    fallback=fallback,
                    native=libraries,
                    **meta,
                )
            ),
            flush=True,
        )
    check(cfg == definition(mode) and os.sched_getaffinity(0) == {2}, "changed worker")


def audit(doc, cache=None):
    mode = doc["mode"]
    cfg = definition(mode)
    fixed = None
    if cache is not None:
        check(host.sha(cache / "input.json") == cfg["catalog"], "wrong source")
        _, _, fixed = prepare(cache, mode, True)
    seen = []

    def validate(kind, r, elapsed):
        n = cfg["count"]
        total = 25 * n
        direct = kind == "decimal"
        missed = total // cfg["every"] if cfg["every"] and direct else 0
        check(
            r["engine"] == kind
            and 0 < elapsed < 250 * 10**9
            and r["count"] == n
            and r["frames"] == total
            and (r["recognized"], r["fallback"]) == (total * int(direct) - missed, missed)
            and 0 < r["early"] <= 3 * n
            and r["early"] <= 75 * n - r["updates"] <= 23 * r["early"]
            and len(r["native"]) == 2
            and r["size"] > total * 28
            and all(
                len(bytes.fromhex(s)) == 32 for s in (*r["native"], r["input"], r["output"], r["packed"])
            ),
            "unexpected conversion",
        )
        if fixed:
            check(all(r[k] == v for k, v in fixed.items()), "inconsistent reference")
        seen.append(
            {k: v for k, v in r.items() if k not in ("engine", "cpu_ns", "recognized", "fallback")}
        )

    analysis = meter.analyse(doc, cfg, PLANS[mode], validate)
    check(len(seen) == 8 and all(w == seen[0] for w in seen), "changed outputs")
    return analysis


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    w = sub.add_parser("worker")
    w.add_argument("cache", type=Path)
    w.add_argument("mode", choices=PLANS)
    m = sub.add_parser("measure")
    m.add_argument("mode", choices=PLANS)
    m.add_argument("path", type=Path)
    m.add_argument("cmd", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.command == "worker":
        worker(a.cache, a.mode)
    else:
        meter.collect(a.path, a.mode, a.cmd, definition(a.mode), PLANS[a.mode], audit)
