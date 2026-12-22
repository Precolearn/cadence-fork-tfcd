"""Same ordered accelerometer values, varying only the lexical layout within each arm."""

import argparse
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import decimal_energy as previous
import paired_meter as meter
from host_energy import check, sha

PLANS = {
    "ordered": ("decimal", "permuted"),
    "swapped": ("decimal", "permuted"),
    "permute": ("encoded", "permuted"),
    "fallback": ("encoded", "permuted"),
}

PERMUTATIONS = tuple(itertools.permutations(range(4)))


def definition(mode):
    cfg = previous.definition("direct")
    paths = [
        "research/ORDER_PROTOCOL.md",
        "tools/order_energy.py",
        "src/tfcd/field_order.py",
        "order/src/lib.rs",
        "order/Cargo.toml",
        "order/decoder/Cargo.toml",
        "order/Cargo.lock",
        "order/build.rs",
        "order/tfcd_order.h",
    ]
    return {
        **{k: v for k, v in cfg.items() if k != "every"},
        "mode": mode,
        "task": "tfcd.field-order.meter.v1",
        "files": {**cfg["files"], **{p: sha(previous.original.ROOT / p) for p in paths}},
    }


def write_line(raw, mode, i):
    if mode == "ordered":
        return raw
    if mode == "swapped":
        return previous.rewrite(raw)
    if mode == "fallback":
        n = raw.index(b",", raw.index(b'"torso":[') + 9)
        return raw[:n] + b"e0" + raw[n:]
    a = raw.index(b',"torso":')
    b = raw.index(b',"arm":')
    c = raw.index(b',"leg":')
    check(raw.startswith(b"{") and raw.endswith(b"}\n"), "unexpected separators")
    fields = (raw[1:a], raw[a + 1 : b], raw[b + 1 : c], raw[c + 1 : -2])
    return b"{" + b",".join(fields[k] for k in PERMUTATIONS[i % 24]) + b"}\n"


def expected(kind, n, mode):
    if kind == "encoded":
        return 0, 0
    if mode == "fallback" or (kind == "decimal" and mode == "swapped"):
        return 0, n
    return n, 0


def prepare(cache, mode):
    import agent_bench as bench
    import numpy as np

    from tfcd.field_order import AnyOrderEncoder

    x, masks, used, early = bench.bits.inputs(cache, False)
    frames = bench.trial.independent(x, 0, np.frombuffer(masks, dtype="u1"))[8:]
    decoder = AnyOrderEncoder()
    data = []
    fingerprint = hashlib.sha256()
    size = 0
    for i, s in enumerate(bench.bits.packets(x)):
        record = write_line(s, mode, i)
        check(len(record) == len(s) + 2 * int(mode == "fallback"), "changed source")
        fingerprint.update(record)
        size += len(record)
        data.append(record)
        prev = decoder.recognized
        out = decoder.encode(record)
        check(
            out == frames[28 * i : 28 * (i + 1)] and decoder.recognized - prev == int(mode != "fallback"),
            "not the original frame",
        )
    n = len(data)
    check(25 * len(masks) == n and 28 * n == len(frames), "layout frame count")
    return (
        data,
        masks,
        dict(
            input=fingerprint.hexdigest(),
            size=size,
            count=len(masks),
            output=bench.trial.sha(masks),
            frames=n,
            packed=bench.trial.sha(frames),
            updates=used,
            early=early,
        ),
    )


def parse(kind, data, result):
    if kind != "permuted":
        return previous.parse(kind, data, result)
    from tfcd.field_order import AnyOrderEncoder
    from tfcd.imu import PENDING, Window

    w = Window()
    codec = AnyOrderEncoder()
    pos = used = early = 0
    for packet in (codec.encode(row) for row in data):
        r = w.feed(packet)
        used += r.additions
        early += r.early
        if r.mask != PENDING:
            result[pos] = r.mask
            pos += 1
    return pos, used, early, codec.recognized, codec.fallback


def worker(cache, mode):
    import host_trial as timer

    from tfcd.artifacts import HOME

    cfg = definition(mode)
    check(
        sha(cache / "input.json") == cfg["catalog"] and 2 in os.sched_getaffinity(0),
        "changed input or affinity",
    )
    os.sched_setaffinity(0, {2})
    data, masks, meta = prepare(cache, mode)
    libs = [sha(HOME / ("libtfcd_" + s + ".so")) for s in ("decimal", "order", "imu")]
    print(json.dumps(cfg), flush=True)
    for j, engine in enumerate(meter.sequence(*PLANS[mode])):
        warm = bytearray(20)
        parse(engine, data[:500], warm)
        check(warm == masks[:20], "changed warmup")
        result = bytearray([255]) * len(masks)
        begin = timer.boundary(j, engine)
        count, used, early, accepted, fallback = parse(engine, data, result)
        cpu = time.thread_time_ns() - begin[2]
        timer.stop(begin)
        check(
            result == masks and (count, used, early) == (len(masks), meta["updates"], meta["early"]),
            "different masks",
        )
        check((accepted, fallback) == expected(engine, len(data), mode), "wrong dispatch")
        print(
            json.dumps(
                dict(
                    engine=engine, cpu_ns=cpu, recognized=accepted, fallback=fallback, native=libs, **meta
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
        check(sha(cache / "input.json") == cfg["catalog"], "wrong source catalog")
        _, _, fixed = prepare(cache, mode)
    seen = []

    def validate(kind, r, elapsed):
        n = cfg["count"]
        total = 25 * n
        check(
            r["engine"] == kind
            and 0 < elapsed < 250 * 10**9
            and r["count"] == n
            and r["frames"] == total
            and (r["recognized"], r["fallback"]) == expected(kind, total, mode)
            and 0 < r["early"] <= 3 * n
            and r["early"] <= 75 * n - r["updates"] <= 23 * r["early"]
            and len(r["native"]) == 3
            and r["size"] == 156143374 + 2 * total * int(mode == "fallback")
            and all(
                len(bytes.fromhex(s)) == 32 for s in (*r["native"], r["input"], r["output"], r["packed"])
            ),
            "unexpected field conversion",
        )
        if fixed:
            check(all(r[k] == v for k, v in fixed.items()), "different independent replay")
        seen.append(
            {k: v for k, v in r.items() if k not in ("engine", "cpu_ns", "recognized", "fallback")}
        )

    analysis = meter.analyse(doc, cfg, PLANS[mode], validate)
    check(len(seen) == 8 and all(x == seen[0] for x in seen), "varying outputs")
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
