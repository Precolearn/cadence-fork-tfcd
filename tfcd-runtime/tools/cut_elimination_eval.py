"""Eliminate cuts only after finishing all forty streams of the current batch."""

import argparse
import gzip
import hashlib
import json
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
import numpy as np
from fault_eval import demand, save
from live_context_eval import ROOT, train_data
from negative_split_eval import NAMES, WIDTH, program
from negative_table_eval import build_driver
from write_reasons_eval import ORDERS

from tfcd.artifacts import digest, fixture

PLAN = "0a0caffe9ed3edeadefb79e62269f370320df1dd1e40408ba3deec707ab01d64"
CODE = "7f954a61f456f2a661305aad0504570a1b8f7b4a9df7fe0e0ea95c52a9be50dd"
PARENT = "9c1135b2be98ccee674c52fa0e23b3f905392dbae44303381789fbe557e99eed"
SOURCE = ROOT / "tools/cut_elimination.c"
DESIGN = ROOT / "research/CUT_ELIMINATION_PROTOCOL.md"
SPLIT = ROOT / "research/evidence/negative-split.json"
BASE = SPLIT.with_name("write-reasons.json")
FIRST = (2027052501, 2027073001, 2027074501, 2027062301, 2027073601, 2027031001, 2027031201)
ORDER = FIRST + tuple(s for s in ORDERS if s not in (*FIRST, 2027072101))
WORLDS = ("fixed", "reversing")
KEYS = {(t, k): f"{t}/{NAMES[k]}" for t in (250, 254) for k in (1, 2, 5)}


def start(har):
    demand(digest(DESIGN) == PLAN and digest(SOURCE) == CODE and digest(SPLIT) == PARENT, "scope")
    split = json.loads(SPLIT.read_bytes())
    demand(
        split["meta"]["har"] == digest(har)
        and digest(BASE) == "bbef84e5e40e29bd33e415f073b7bdeddc34a11d871ab7e217b18857213e2735",
        "sources",
    )
    old = json.loads(BASE.read_bytes())
    demand(len(ORDER) == 199 and sorted((*ORDER, 2027072101)) == sorted(old["starts"]), "order")
    return {key: split["panels"][key]["passed"] for key in KEYS.values()}, old


def compile_driver(tmp):
    body, sep, _ = (ROOT / "tools/negative_table.c").read_text().partition("int main(")
    demand(sep and "static void focus(" in body, "table driver")
    with (tmp / "table_paths.h").open("x") as f:
        f.write(body)
    return build_driver(tmp, SOURCE, *program())


def draws(data, seed):
    rows, labels = data
    for i, m in enumerate(fixture()[0]):
        a, b, idx = hard.draw_balanced(rows, labels, np.random.default_rng([seed + i, 55]))
        order = hashlib.sha256(np.asarray(idx, "<u4").tobytes()).hexdigest()
        for w in range(2):
            if w:
                b[160:300] ^= 1
                b[420:560] ^= 1
            yield m.tobytes() + a.astype("<f8").tobytes() + b.astype("<u8").tobytes(), b.copy(), order


def cuts(live):
    for pair, name in KEYS.items():
        for a, b in live[name]:
            yield pair, name, a, b


def chunk(job):
    exe, packet = job
    raw = subprocess.check_output([exe], input=packet)
    demand(raw and len(raw) % 112 == 0, "complete paths")
    return raw


def read_trial(raw, live, y):
    table = np.frombuffer(raw, "u1").reshape(-1, 112)
    good = (np.unpackbits(table[:, 2:87], axis=1, bitorder="little")[:, 60:] == y[60:]).sum(1)
    out = []
    pos = 0
    for code, _, a, b in cuts(live):
        start = pos
        left = a
        while left < b:
            demand(pos < len(table) and tuple(table[pos, :2]) == code, "column")
            lo, hi, used, stored = WIDTH.unpack(table[pos, -24:])
            demand(-32 <= lo <= left < hi <= 32 and (pos == start or lo == left), "chain")
            demand(used >= stored and bool(table[pos, 87] & 2) == bool(used), "events")
            left = hi
            pos += 1
        edges = table[start:pos, 88:104].copy().view("<f8")[:, 0]
        edges[0] = a
        out.append((edges, good[start:pos]))
    demand(pos == len(table), "unexpected record")
    return out


def narrow(live, streams, base):
    demand(
        len(streams) == 40 and all(len(v) == sum(map(len, live.values())) for v in streams), "full batch"
    )
    next_set = {key: [] for key in live}
    log = []
    for j, (_, name, a, b) in enumerate(cuts(live)):
        lines = [s[j] for s in streams]
        left = np.unique(np.concatenate([r[0] for r in lines]))
        totals = (
            np.stack([score[np.searchsorted(x, left, side="right") - 1] for x, score in lines])
            .reshape(20, 2, -1)
            .sum(0)
        )
        margin = totals - np.asarray(base)[:, None]
        allowed = margin.min(0) >= 0
        edges = np.flatnonzero(np.diff(np.r_[False, allowed, False]))
        stops = [*left.tolist(), b]
        kept = [[stops[u], stops[v]] for u, v in edges.reshape(-1, 2)]
        next_set[name].extend(kept)
        signed = hashlib.sha256(left.astype("<f8").tobytes() + margin.astype("<i4").tobytes()).hexdigest()
        log.append(
            dict(
                name=name,
                span=[a, b],
                segments=len(left),
                worst=margin.min(1).tolist(),
                best_floor=int(margin.min(0).max()),
                kept=kept,
                signature=signed,
            )
        )
    return next_set, log


def run(har, out, workers):
    live, old = start(har)
    demand(1 <= workers <= 8, "workers")
    data = train_data(har)[0][:2]
    out.mkdir()
    path = out / "cuts.gz"
    history = []
    trace = hashlib.sha256()
    with (
        TemporaryDirectory() as tmp,
        path.open("xb") as f,
        gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as tape,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        driver = compile_driver(Path(tmp))
        for seed in ORDER:
            targets = list(cuts(live))
            if not targets:
                break
            bundle = struct.pack("<I", len(targets)) + b"".join(
                struct.pack("<BBdd", *code, a, b) for code, _, a, b in targets
            )
            trials = list(draws(data, seed))
            jobs = [(driver, packet + bundle) for packet, _, _ in trials]
            sizes = []
            streams = []
            for raw, (_, y, _) in zip(pool.map(chunk, jobs), trials, strict=True):
                trace.update(raw)
                tape.write(raw)
                sizes.append(len(raw) // 112)
                streams.append(read_trial(raw, live, y))
            idx = old["starts"].index(seed)
            base = [old["now"][w][idx][0] for w in WORLDS]
            live, _ = narrow(live, streams, base)
            history.append(dict(seed=seed, sizes=sizes, orders=[h for _, _, h in trials[::2]]))
            print(len(history), seed, sum(sizes), [len(z) for z in live.values()], flush=True)
    save(
        out / "groups.json",
        dict(
            schema="tfcd.cut-inputs.v1",
            protocol=PLAN,
            driver=CODE,
            parent=PARENT,
            har=digest(har),
            groups=history,
            archive=digest(path),
            trace=trace.hexdigest(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    run(opt.har, opt.out, opt.workers)
