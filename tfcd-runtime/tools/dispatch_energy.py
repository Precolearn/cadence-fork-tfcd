"""Reproduce continuous lexical failures and check a conservative native bypass."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import agent_energy as first
import order_energy as order
import paired_meter as meter
from host_energy import check, sha

PLANS = {
    "decimal": ("permuted", "selective"),
    "regular": ("permuted", "selective"),
    "bursts": ("permuted", "selective"),
    "direct": ("encoded", "selective"),
}


def definition(mode):
    cfg = order.definition("permute")
    paths = (
        "research/DISPATCH_PROTOCOL.md",
        "tools/dispatch_energy.py",
        "src/tfcd/dispatch.py",
        "tests/test_dispatch.py",
    )
    return {
        **cfg,
        "mode": mode,
        "task": "tfcd.dispatch.experiment.v1",
        "files": {**cfg["files"], **{p: sha(first.ROOT / p) for p in paths}},
    }


def expected(kind, n, mode):
    if kind == "encoded":
        return 0, 0, 0
    if mode == "regular":
        return n, 0, 0
    misses = n if mode != "bursts" else n // 40 * 20 + min(n % 40, 20)
    tries = 4 if mode != "bursts" else n // 40 * 4 + min(n % 40, 4)
    return n - misses, misses, max(0, misses - tries) if kind == "selective" else 0


def prepare(cache, mode):
    import agent_bench as bench
    import numpy as np

    from tfcd.dispatch import SelectiveEncoder

    x, masks, used, early = bench.bits.inputs(cache, False)
    frames = bench.trial.independent(x, 0, np.frombuffer(masks, dtype="u1"))[8:]
    data = []
    codec = SelectiveEncoder()
    digest = hashlib.sha256()
    length = 0
    for i, line in enumerate(bench.bits.packets(x)):
        exp = mode in ("decimal", "direct") or (mode == "bursts" and i % 40 < 20)
        raw = order.write_line(line, "fallback" if exp else "permute", i)
        check(len(raw) == len(line) + 2 * int(exp), "changed input length")
        data.append(raw)
        digest.update(raw)
        length += len(raw)
        check(codec.encode(raw) == frames[28 * i : 28 * (i + 1)], "different input packet")
    n = len(data)
    check(
        n == 25 * len(masks)
        and (codec.recognized, codec.fallback, codec.bypassed) == expected("selective", n, mode),
        "incorrect path selection",
    )
    return (
        data,
        masks,
        dict(
            input=digest.hexdigest(),
            size=length,
            count=len(masks),
            output=bench.trial.sha(masks),
            frames=n,
            packed=bench.trial.sha(frames),
            updates=used,
            early=early,
        ),
    )


def parse(kind, data, result):
    if kind != "selective":
        return (*order.parse(kind, data, result), 0)
    from tfcd.dispatch import SelectiveEncoder
    from tfcd.imu import PENDING, Window

    w = Window()
    codec = SelectiveEncoder()
    pos = used = early = 0
    for packet in (codec.encode(row) for row in data):
        r = w.feed(packet)
        used += r.additions
        early += r.early
        if r.mask != PENDING:
            result[pos] = r.mask
            pos += 1
    return pos, used, early, codec.recognized, codec.fallback, codec.bypassed


def worker(cache, mode):
    import host_trial as timer

    from tfcd.artifacts import HOME

    cfg = definition(mode)
    check(sha(cache / "input.json") == cfg["catalog"] and 2 in os.sched_getaffinity(0), "changed input")
    os.sched_setaffinity(0, {2})
    data, masks, meta = prepare(cache, mode)
    libs = [sha(HOME / ("libtfcd_" + s + ".so")) for s in ("decimal", "order", "imu")]
    print(json.dumps(cfg), flush=True)
    for j, kind in enumerate(meter.sequence(*PLANS[mode])):
        warm = bytearray(20)
        check(
            parse(kind, data[:500], warm)[3:] == expected(kind, 500, mode) and warm == masks[:20],
            "wrong warmup",
        )
        result = bytearray([255]) * len(masks)
        begin = timer.boundary(j, kind)
        n, used, early, direct, other, skipped = parse(kind, data, result)
        cpu = time.thread_time_ns() - begin[2]
        timer.stop(begin)
        check(
            result == masks and (n, used, early) == (len(masks), meta["updates"], meta["early"]),
            "different recognition",
        )
        check((direct, other, skipped) == expected(kind, len(data), mode), "different number of calls")
        print(
            json.dumps(
                dict(
                    engine=kind,
                    cpu_ns=cpu,
                    native=libs,
                    recognized=direct,
                    fallback=other,
                    bypassed=skipped,
                    **meta,
                )
            ),
            flush=True,
        )
    check(cfg == definition(mode) and os.sched_getaffinity(0) == {2}, "changed worker")


def audit(doc, cache=None):
    mode = doc["mode"]
    cfg = definition(mode)
    common = []
    if cache:
        check(sha(cache / "input.json") == cfg["catalog"], "wrong source")
        _, _, ref = prepare(cache, mode)

    def validate(kind, r, elapsed):
        total = 25 * cfg["count"]
        n = expected("selective", total, mode)[1]
        check(
            r["engine"] == kind
            and r["frames"] == total
            and r["count"] == cfg["count"]
            and (r["recognized"], r["fallback"], r["bypassed"]) == expected(kind, total, mode)
            and 0 < elapsed < 250 * 10**9
            and len(r["native"]) == 3
            and r["size"] == 156143374 + 2 * n
            and 0 < r["early"] <= 75 * r["count"] - r["updates"] <= 23 * r["early"]
            and all(
                len(bytes.fromhex(k)) == 32 for k in (*r["native"], r["input"], r["output"], r["packed"])
            ),
            "wrong dispatch",
        )
        if cache:
            check(all(r[k] == v for k, v in ref.items()), "input differs from independent replay")
        common.append(
            {
                k: v
                for k, v in r.items()
                if k not in ("cpu_ns", "engine", "recognized", "fallback", "bypassed")
            }
        )

    analysis = meter.analyse(doc, cfg, PLANS[mode], validate)
    check(len(common) == 8 and all(v == common[0] for v in common), "nonuniform outputs")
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
