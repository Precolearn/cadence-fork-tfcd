"""Enumerate every binary write truth table under the same fixed positive rule."""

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
from check_context_lock import votes
from context_lock_build import build, replace_one
from fault_eval import demand, save
from live_context_eval import ROOT, train_data
from margin_grid_eval import DRIVER, PRIMITIVES, mask
from switch_confirm_eval import windows
from switch_outage_eval import CONFIRM, CUTS, PARENT, PERSON, PHASE, shifted
from write_reasons_eval import ORDERS, variant

from tfcd.artifacts import digest, fixture

PLAN = "7287794b26b2d8a267fd74273020668d065baa3ad556508c5234dce084a25825"
DESIGN = ROOT / "research/NEGATIVE_TABLE_PROTOCOL.md"
SOURCE = ROOT / "tools/negative_table.c"
CODE = "3dc9bbd03f2edc476430032191c09fc86d8a526f60ba200a28cba4423c188139"
ORDER = tuple(dict.fromkeys([2027072101, 2027051501, 2027031601, 20200, *ORDERS]))
LETTERS = tuple(range(256))
DELAY = 596
NOW = 86
# These diagnostics exist only in the single-caller executable. The two
# counters are reset even between normal and faulted copies of the same rule.
TRACK = """
use core::sync::atomic::{AtomicU8,Ordering::Relaxed};
static NEGATIVE: AtomicU8=AtomicU8::new(0);
static SEEN: AtomicU8=AtomicU8::new(0);
#[no_mangle]
pub extern "C" fn select_table(rule:u8) {
    NEGATIVE.store(rule,Relaxed);
    SEEN.store(0,Relaxed);
}
#[no_mangle]
pub extern "C" fn visited_entries() -> u8 { SEEN.load(Relaxed) }
"""
PREDICATE = """
let location = u8::from(write_conflict) | (u8::from(self.ans.mode == 1)<<1)
    | (u8::from(self.votes(self.context, &self.last_key, enabled)[a] < 0.2)<<2);
let insert = if reward {location != 0} else {
    let bit=1u8<<location;
    SEEN.fetch_or(bit,Relaxed);
    (NEGATIVE.load(Relaxed) & bit) != 0
};"""


def table_actor():
    act, ctl, _ = variant("m7")
    old = "let insert = write_conflict || self.ans.mode == 1 || self.votes(self.context, &self.last_key, enabled)[a] < 0.2;"
    return replace_one(act, old, PREDICATE) + TRACK, ctl


def compiler(folder):
    return build_driver(folder, SOURCE, *table_actor())


def build_driver(folder, harness, actor, control):
    base = ROOT / "tools/issued_outcome.c"
    demand(
        digest(SOURCE) == CODE
        and digest(base) == PRIMITIVES
        and digest(ROOT / "tools/single_fault.c") == DRIVER,
        "history driver",
    )
    lib = build(folder / "actor", actor, control)
    stub, tag, _ = base.read_text().partition("static void outcome(")
    demand(tag and "static void apply(" in stub, "primitives")
    with (folder / "issued_primitives.h").open("x") as f:
        f.write(stub)
    exe = folder / "enumerate"
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-fno-fast-math",
            "-static",
            "-I",
            str(ROOT / "native"),
            "-I",
            str(ROOT / "tools"),
            "-I",
            str(folder),
            str(harness),
            str(lib.with_suffix(".a")),
            "-lm",
            "-pthread",
            "-ldl",
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


def run(arg):
    exe, records, data, late = arg
    packet = struct.pack("<H", len(records)) + bytes(records) + data
    result = subprocess.check_output([exe, "focus" if late else "now"], input=packet)
    demand(len(result) == len(records) * (DELAY * 2 if late else NOW), "length")
    return result


def panels(exe, pool):
    m, x, y = shifted()
    i = PERSON
    peer = (i + 10) % 20
    data = (
        m[i].tobytes()
        + x[i].tobytes()
        + y[i].tobytes()
        + x[peer].tobytes()
        + fixture()[2][peer].tobytes()
        + mask("delayed", PHASE, i).tobytes()
    )
    raw = b"".join(pool.map(run, [(exe, LETTERS[t : t + 16], data, True) for t in range(0, 256, 16)]))
    cells = np.frombuffer(raw, "u1").reshape(-1, DELAY)
    seen = np.unpackbits(cells[:, :-1], axis=1, bitorder="little").reshape(-1, 7, 680)
    first, drop = windows(seen[:, 0] == y[i], CUTS)
    good = (
        (first > 0).all(1)
        & (first <= 42).all(1)
        & ~drop.any(1)
        & (seen[:, 2] == x[peer, :, :2].argmax(1)).all(1)
    )
    return raw, set(np.flatnonzero(good.reshape(-1, 2).all(1)).tolist())


def batch(exe, pool, data, seed, candidates):
    x0, y0 = data
    jobs = []
    controls = []
    gold = []
    indices = []
    for i, m in enumerate(fixture()[0]):
        x, orig, index = hard.draw_balanced(x0, y0, np.random.default_rng([seed + i, 55]))
        indices.append(hashlib.sha256(np.asarray(index, dtype="<u4").tobytes()).hexdigest())
        for reverse in (False, True):
            y = orig.copy()
            if reverse:
                y[160:300] ^= 1
                y[420:560] ^= 1
            jobs.append(
                (
                    exe,
                    candidates,
                    m.tobytes() + x.astype("<f8").tobytes() + y.astype("<u8").tobytes(),
                    False,
                )
            )
            refs = votes(x, y, x[:0], lengths=(48, 96))
            controls.append([int((np.array(list(map(int, v)))[60:] == y[60:]).sum()) for v, _ in refs])
            gold.append(y)
    raw = b"".join(pool.map(run, jobs))
    cells = np.frombuffer(raw, "u1").reshape(40, len(candidates), NOW)
    answers = np.unpackbits(cells[:, :, :-1], axis=2, bitorder="little")
    hits = (answers[:, :, 60:] == np.array(gold)[:, None, 60:]).sum(2).reshape(20, 2, -1).sum(0)
    bar = np.array(controls).reshape(20, 2, 3).sum(0)
    passed = {t for t, v in zip(candidates, hits.T, strict=True) if (v >= bar[:, 0]).all()}
    return raw, dict(orders=indices, controls=bar.tolist(), tables=list(candidates), seed=seed), passed


def generate(har, folder, workers):
    demand(digest(DESIGN) == PLAN and digest(CONFIRM) == PARENT and 1 <= workers <= 8, "contract")
    demand(len(ORDER) == 200 and json.loads(CONFIRM.read_bytes())["har"] == digest(har), "training pool")
    data = train_data(har)[0][:2]
    folder.mkdir()
    history = folder / "decisions.gz"
    trace = hashlib.sha256()
    batches = []
    with (
        TemporaryDirectory() as tmp,
        ThreadPoolExecutor(max_workers=workers) as pool,
        history.open("xb") as f,
        gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as tape,
    ):
        exe = compiler(Path(tmp))
        block, alive = panels(exe, pool)
        trace.update(block)
        tape.write(block)
        print("focus", len(alive), flush=True)
        for index, seed in enumerate(ORDER):
            rules = sorted(alive) if index else LETTERS
            raw, meta, good = batch(exe, pool, data, seed, rules)
            trace.update(raw)
            tape.write(raw)
            batches.append(meta)
            alive.intersection_update(good)
            print(seed, len(rules), len(good), len(alive), flush=True)
            if not alive:
                break
    save(
        folder / "inputs.json",
        dict(
            schema="tfcd.negative-inputs.v1",
            protocol=PLAN,
            driver=CODE,
            parent=PARENT,
            har=digest(har),
            archive=digest(history),
            trace=trace.hexdigest(),
            batches=batches,
            remaining=sorted(alive),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    generate(args.har, args.folder, args.workers)
