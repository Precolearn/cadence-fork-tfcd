"""Reissue all negative-table histories with separate Boolean switches and sealed calls."""

import argparse
import ctypes as ct
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from check_bank_count import samples
from check_cohort_alarm import read
from check_context_lock import check
from check_expiry import Host
from check_issued_outcome import replay
from check_reasons_immediate import source
from context_lock_build import build

from tfcd.artifacts import fixture
from tfcd.session import native

HOOK = """
use core::sync::atomic::{AtomicBool,Ordering};
static ALLOWED: [AtomicBool; 8] = [const {AtomicBool::new(false)};8];
static TOUCHED: [AtomicBool; 8] = [const {AtomicBool::new(false)};8];
#[no_mangle]
pub extern "C" fn entry(pos: usize, value: bool) {
    ALLOWED[pos].store(value,Ordering::SeqCst);
    TOUCHED[pos].store(false,Ordering::SeqCst);
}
#[no_mangle]
pub extern "C" fn used_entry(pos: usize) -> bool {TOUCHED[pos].load(Ordering::SeqCst)}
fn accept(success: bool, pos:u8) -> bool {
    if success {return pos != 0;}
    let j=usize::from(pos);
    TOUCHED[j].store(true,Ordering::SeqCst);
    ALLOWED[j].load(Ordering::SeqCst)
}
"""


def actor():
    src, ctl = source("n4")
    old = "let rules = [4u8, 7u8];\n        if (flag & rules[reward as usize]) != 0"
    check(src.count(old) == 1, "insertion site")
    return src.replace(old, "if accept(reward,flag)") + HOOK, ctl


def switches(path, number):
    lib = native(path)
    lib.entry.argtypes = [ct.c_size_t, ct.c_bool]
    lib.entry.restype = None
    lib.used_entry.argtypes = [ct.c_size_t]
    lib.used_entry.restype = ct.c_bool
    for index, char in enumerate(reversed(f"{number:08b}")):
        lib.entry(index, char == "1")
        check(not lib.used_entry(index), "reset")
    return lib


def touched(lib):
    return sum(2**i for i in range(8) if lib.used_entry(i))


def focus(job):
    path, rule, data = job
    models, streams, _ = fixture()
    for slot, fault in enumerate([-1, 8]):
        block = data[596 * slot : 596 * (slot + 1)]
        lib = switches(path, rule)
        replay(("matched", path, models[17], streams[17], streams[7], block[:-1], fault))
        check(touched(lib) == block[-1], f"delayed addresses {rule}/{fault}")
    return 2


def immediate(job):
    path, model, x, labels, rules, data = job
    for i, rule in enumerate(rules):
        lib = switches(path, rule)
        host = Host(lib, model, x, labels)
        previous = None
        block = data[i * 86 : (i + 1) * 86]
        steps = int.from_bytes(block[:-1], "little")
        for t in range(680):
            host.next(t, previous, "timely")
            previous = host.frame[11]
            if previous != (steps >> t) & 1:
                raise ValueError(f"issued action {rule}/{t}")
        check(touched(lib) == block[-1], f"immediate addresses {rule}")
    return len(rules)


def jobs(path, har, tape, batches):
    pool = read(har)[0]
    for info in batches:
        for m, (x, y, _) in zip(fixture()[0], samples(pool, info["seed"]), strict=True):
            for world in range(2):
                truth = y.copy()
                if world:
                    truth[160:300] ^= 1
                    truth[420:560] ^= 1
                for i in range(0, len(info["tables"]), 32):
                    rules = info["tables"][i : i + 32]
                    block = tape.read(len(rules) * 86)
                    check(len(block) == len(rules) * 86, "immediate length")
                    yield path, m, x, truth, rules, block


def verify(folder, har, workers):
    check(1 <= workers <= 8, "workers")
    batches = json.loads((folder / "inputs.json").read_bytes())["batches"]
    check(batches and batches[0]["tables"] == list(range(256)), "first batch")
    with (
        TemporaryDirectory() as tmp,
        gzip.open(folder / "decisions.gz", "rb") as tape,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        path = build(Path(tmp) / "independent", *actor())
        items = [(path, t, tape.read(1192)) for t in range(256)]
        count = 0
        for n in pool.map(focus, items):
            count += n
            if count % 32 == 0:
                print("focus", count, flush=True)
        observed = 0
        for n in pool.map(immediate, jobs(path, har, tape, batches)):
            observed += n
            if observed % 512 == 0:
                print("immediate", observed, flush=True)
        check(
            not tape.read(1) and count == 512 and observed == 40 * sum(len(b["tables"]) for b in batches),
            "coverage",
        )
        print(
            "Reissued",
            count,
            "delayed and",
            observed,
            "immediate paths including actual negative branches.",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    verify(opt.folder, opt.har, opt.workers)
