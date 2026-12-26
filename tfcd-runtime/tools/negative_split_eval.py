"""Partition the continuous negative-write tests, changing only address one."""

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
from context_lock_build import replace_one
from fault_eval import demand, save
from live_context_eval import ROOT, train_data
from margin_grid_eval import mask
from negative_table_eval import ORDER, build_driver, shifted, table_actor

from tfcd.artifacts import digest, fixture

PLAN = "157cb41f8aeecc1cf41f5f003541845b26a505435afb5bcd8ad41d10b47014f1"
SOURCE = ROOT / "tools/negative_split.c"
CODE = "d36464105259bec75213f7b56481b9eb7c7f130f45b511273fe8bf5b230eccb1"
DESIGN = ROOT / "research/NEGATIVE_SPLIT_PROTOCOL.md"
TABLE = ROOT / "research/evidence/negative-table.json"
PREVIOUS = "fb02a1b3bf43ee1062ffa15dbc9c01a48ce631738d7deb6abe70ecc38391b30d"
ANCHOR = ORDER[0]
WIDTH = struct.Struct("<ddII")
NAMES = ("vote_high", "vote_low", "fast_high", "fast_low", "gap_high", "gap_low", "local_against")
HOOK = """
use core::sync::atomic::{AtomicU32,AtomicU64};
static SPLIT: AtomicU8=AtomicU8::new(0);
static CUTPOINT: AtomicU64=AtomicU64::new(0);
static BOUNDS: [AtomicU64;2]=[const {AtomicU64::new(0)};2];
static COUNTS: [AtomicU32;2]=[const {AtomicU32::new(0)};2];

#[no_mangle]
pub extern "C" fn set_split(which:u8, cut:f64) {
    SPLIT.store(which,Relaxed);
    CUTPOINT.store(cut.to_bits(),Relaxed);
    BOUNDS[0].store((-32.0f64).to_bits(),Relaxed);
    BOUNDS[1].store(32.0f64.to_bits(),Relaxed);
    COUNTS[0].store(0,Relaxed);
    COUNTS[1].store(0,Relaxed);
}
#[no_mangle]
pub extern "C" fn split_value(j:u32) -> f64 {
    f64::from_bits(BOUNDS[j as usize].load(Relaxed))
}
#[no_mangle]
pub extern "C" fn split_count(j:u32) -> u32 { COUNTS[j as usize].load(Relaxed) }

// Single caller. Even a discarded projection constrains this trial's interval.
fn use_negative(v:f64,f:f64,d:f64)->bool {
    let axis=SPLIT.load(Relaxed);
    let z=[v,f,v-f,d][usize::from(axis/2)];
    assert!(z.is_finite() && z.abs()<31.0);
    let write=if axis==6 {d<=0.} else {
        let greater=z>f64::from_bits(CUTPOINT.load(Relaxed));
        let j=u32::from(greater);
        let old=split_value(j);
        let next=if greater {old.min(z)} else {old.max(z)};
        BOUNDS[j as usize].store(next.to_bits(),Relaxed);
        greater == (axis%2==0)
    };
    COUNTS[0].fetch_add(1,Relaxed);
    if write { COUNTS[1].fetch_add(1,Relaxed); }
    write
}
"""


def program():
    src, control = table_actor()
    marker = "self.fallback.add(obs, a, reward);"
    src = replace_one(src, marker, "let prior_local = self.fallback.votes(&obs);\n        " + marker)
    branch = "(NEGATIVE.load(Relaxed) & bit) != 0"
    body = """if location == 1 {
        use_negative(signed,self.fast,prior_local[a]-prior_local[1-a])
    } else { (NEGATIVE.load(Relaxed) & bit) != 0 }"""
    return replace_one(src, branch, body) + HOOK, control


def cases(har):
    models, x, y = shifted()
    packet = (
        models[17].tobytes()
        + x[17].tobytes()
        + y[17].tobytes()
        + x[7].tobytes()
        + fixture()[2][7].tobytes()
        + mask("delayed", 1, 17).tobytes()
    )
    yield "clean", packet
    yield "fault", packet
    rows, labels = train_data(har)[0][:2]
    for i, m in enumerate(models):
        a, b, _ = hard.draw_balanced(rows, labels, np.random.default_rng([ANCHOR + i, 55]))
        for w in range(2):
            if w:
                b[160:300] ^= 1
                b[420:560] ^= 1
            yield "now", m.tobytes() + a.astype("<f8").tobytes() + b.astype("<u8").tobytes()


def sweep(args):
    exe, mode, packet = args
    records = subprocess.check_output([exe, mode], input=packet)
    step = (86 if mode == "now" else 596) + 2 + WIDTH.size
    demand(len(records) % step == 0 and len(records) >= 14 * step, "length")
    return len(records) // step, records


def compile_split(tmp):
    body, sep, _ = (ROOT / "tools/negative_table.c").read_text().partition("int main(")
    demand(sep and "static void focus(" in body, "table driver")
    with (tmp / "table_paths.h").open("x") as f:
        f.write(body)
    return build_driver(tmp, SOURCE, *program())


def run(har, folder, workers):
    demand(digest(DESIGN) == PLAN and digest(SOURCE) == CODE and digest(TABLE) == PREVIOUS, "protocol")
    demand(1 <= workers <= 8 and digest(har) == json.loads(TABLE.read_bytes())["tape"]["har"], "inputs")
    folder.mkdir()
    archive = folder / "branches.gz"
    counts = []
    trace = hashlib.sha256()
    with (
        TemporaryDirectory() as tmp,
        ThreadPoolExecutor(max_workers=workers) as pool,
        archive.open("xb") as out,
        gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as tape,
    ):
        executable = compile_split(Path(tmp))
        jobs = [(executable, mode, packet) for mode, packet in cases(har)]
        for n, blob in pool.map(sweep, jobs):
            counts.append(n)
            trace.update(blob)
            tape.write(blob)
            print(len(counts), n, sum(counts), flush=True)
    demand(len(counts) == 42, "panel")
    save(
        folder / "counts.json",
        dict(
            schema="tfcd.negative-split-input.v1",
            protocol=PLAN,
            parent=PREVIOUS,
            driver=CODE,
            har=digest(har),
            trace=trace.hexdigest(),
            archive=digest(archive),
            counts=counts,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    run(opt.har, opt.folder, opt.workers)
