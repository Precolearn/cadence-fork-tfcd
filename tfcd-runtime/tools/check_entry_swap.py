"""Reconstruct swap trajectories through the sealed interface using literal address tables."""

import argparse
import ctypes as ct
import gzip
import hashlib
import io
import json
import struct
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

from check_bank_count import nearest, samples
from check_cohort_alarm import read as population
from check_context_lock import ROOT, check
from check_expiry import Host
from check_followup_immediate import points
from check_reasons_immediate import source
from context_lock_build import build

from tfcd.artifacts import digest, fixture
from tfcd.session import native

STARTS = (2027085501, 2027098201)
NAMES = ["fast5-0", "gap5-0", "fast7-0", "gap7-0", "gap7-1"]
PAIRS = [(3, 0), (0, 3), (3, 1), (1, 3), (3, 2), (2, 3), (3, 4), (4, 3)]
CUTS = [60, 160, 300, 420, 560, 680]
HOOK = """
use core::sync::atomic::{AtomicU32,Ordering::SeqCst};
static CURSOR:AtomicU32=AtomicU32::new(0);
static RULES:AtomicU32=AtomicU32::new(0);
static TRACE:AtomicU32=AtomicU32::new(0);
#[no_mangle]
pub extern "C" fn configure_path(prefix_len:u32,front:u32,back:u32) {
    RULES.store(prefix_len*256+front*16+back,SeqCst);
    CURSOR.store(0,SeqCst);
}
#[no_mangle]
pub extern "C" fn take_event()->u32 { TRACE.load(SeqCst) }
"""


def build_rules(home):
    act, ctl = source("n4")
    original = "let rules = [4u8, 7u8];\n        if (flag & rules[reward as usize]) != 0"
    check(act.count(original) == 1, "controller shape")
    options = []
    fixed = points()
    for name in NAMES:
        label, _, _, threshold = fixed[name]
        base, kind = label.split("/")
        value = "self.fast>" if kind == "fast_high" else "self.last_votes[a]-self.fast<="
        options.append(
            f"if reward {{flag!=0}} else if flag==1 {{ {value}{threshold} }} else {{ ({base}u8>>flag)&1!=0 }}"
        )
    rule = (
        """let l=["""
        + ",".join(options)
        + """];
        let batch=RULES.load(SeqCst);
        let j=CURSOR.fetch_add(1,SeqCst);
        let index=if j<batch/256 {(batch>>4)&15} else {batch&15};
        let mut stamp=0u32;
        for &z in l.iter().rev() {stamp=stamp*2+u32::from(z);}
        TRACE.store((stamp<<4)+(u32::from(reward)<<3)+u32::from(flag),SeqCst);
        if l[index as usize]"""
    )
    return build(home, act.replace(original, rule) + HOOK, ctl)


def reissue(lib, model, x, y, dest, first, second, length, cells=None):
    lib.configure_path(length, first, second)
    host = Host(lib, model, x, y)
    last = None
    for j in range(680):
        host.next(j, last, "timely")
        last = host.frame[11]
        check(last == (dest >> j) & 1, "shadow action")
        if cells is not None and j:
            check(lib.take_event() == cells[j - 1], "observed condition")


def count(a):
    return [((a >> lo) & ((1 << (hi - lo)) - 1)).bit_count() for lo, hi in pairwise(CUTS)]


def read(tape, n):
    b = tape.read(n)
    check(len(b) == n, "short record")
    return b


def route(tape, masks, paths, first, second, truth, verify):
    want = 1 << (4 + first)
    other = 1 << (4 + second)
    different = [bool(q & want) != bool(q & other) for q in masks]
    same = [j for j, d in enumerate(different) if not d]
    probe = sorted({same[j] for j in (0, len(same) // 2, -1)}) if same else []
    prev = paths[second]
    changes = []
    for j, changing in enumerate(different):
        if not changing and j not in probe:
            continue
        width = int.from_bytes(read(tape, 2), "little")
        check(width == j + 1, "prefix")
        action = int.from_bytes(read(tape, 85), "little")
        verify(action, first, second, width)
        delta = action ^ prev
        check(delta % (1 << width) == 0, "causal isolation")
        if changing:
            gain = count(delta & (prev ^ truth))
            loss = count(delta & (action ^ truth))
            changes.append(
                [
                    j,
                    masks[j] % 16,
                    int(bool(masks[j] & want)),
                    (delta & -delta).bit_length() - 1,
                    delta.bit_count(),
                    gain,
                    loss,
                    sum(gain) - sum(loss),
                ]
            )
        else:
            check(not delta, "same effect")
        prev = action
    check(prev == paths[first], "path end")
    net = [b - a for a, b in zip(count(prev ^ truth), count(paths[second] ^ truth), strict=True)]
    check(sum(net) == sum(q[-1] for q in changes), "endpoints")
    return dict(changes=changes, same=probe, segments=net)


def audit(job):
    dll, model, x, y, raw = job
    lib = native(dll)
    lib.configure_path.argtypes = [ct.c_uint32] * 3
    lib.configure_path.restype = None
    lib.take_event.restype = ct.c_uint32
    tape = io.BytesIO(raw)
    truth = sum(int(v) << i for i, v in enumerate(y))
    baseline = sum(int(v) << (60 + i) for i, v in enumerate(nearest(x, y, 48)))
    paths = []
    masks = []

    def verify(action, first, second, width, cells=None):
        reissue(lib, model, x, y, action, first, second, width, cells)

    for i in range(5):
        action = int.from_bytes(read(tape, 85), "little")
        entries = struct.unpack("<679H", read(tape, 1358))
        verify(action, i, i, 0, entries)
        paths.append(action)
        masks.append(entries)
    directions = [route(tape, masks[a], paths, a, b, truth, verify) for a, b in PAIRS]
    segments = [count(~(q ^ truth)) for q in [baseline, *paths]]
    check(not tape.read(1), "end of group")
    return dict(segments=segments, directions=directions)


def overview(group):
    result = []
    for idx in range(8):
        rows = [d["directions"][idx] for d in group]
        effects = [(i, q[0], q[-1]) for i, r in enumerate(rows) for q in r["changes"]]
        ends = [] if not effects else [list(f(effects, key=lambda v: v[-1])) for f in (min, max)]
        values = [v for _, _, v in effects]
        outcomes = [sum(x < 0 for x in values), values.count(0), sum(x > 0 for x in values)]
        result.append(
            dict(
                extremes=ends,
                net=sum(values),
                outcomes=outcomes,
                identical=sum(q[3] < 0 for r in rows for q in r["changes"]),
                same=sum(len(r["same"]) for r in rows),
            )
        )
    return result


def verify(folder, har, report, workers):
    check(1 <= workers <= 8, "workers")
    old = ROOT / "research/evidence"
    protocol = digest(ROOT / "research/ENTRY_SWAP_PROTOCOL.md")
    info = json.loads((folder / "groups.json").read_bytes())
    archive = folder / "swaps.gz"
    h = hashlib.sha256()
    data = population(har)[0]
    models = fixture()[0]
    groups = []
    panels = []
    paths = 0
    with (
        TemporaryDirectory() as home,
        gzip.open(archive, "rb") as tape,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        lib = build_rules(Path(home) / "swap")
        for seed, group in zip(STARTS, info["groups"], strict=True):
            ids = []
            jobs = []
            sizes = group["sizes"]
            check(len(sizes) == 40, "pairs")
            for i, (x, y, token) in enumerate(samples(data, seed)):
                ids.append(token)
                for w in (0, 1):
                    z = y.copy()
                    if w:
                        z[160:300] ^= 1
                        z[420:560] ^= 1
                    n = sizes[2 * i + w]
                    check(7215 <= n <= 7215 + 679 * 8 * 87, "count")
                    blob = read(tape, n)
                    h.update(blob)
                    jobs.append((lib, models[i], x, z, blob))
            groups.append(dict(seed=seed, sizes=sizes, inputs=ids))
            rows = list(pool.map(audit, jobs))
            for j, label in enumerate(["fixed", "reversing"]):
                picked = rows[j::2]
                roll = overview(picked)
                paths += 100 + sum(r["same"] + sum(r["outcomes"]) for r in roll)
                panels.append(dict(seed=seed, world=label, people=picked, summary=roll))
            print(seed, paths, flush=True)
        check(not tape.read(1), "extra")
    check(
        info
        == dict(
            schema="tfcd.entry-swap-inputs.v1",
            protocol=protocol,
            driver=digest(ROOT / "tools/entry_swap.c"),
            follow=digest(old / "cut-followup.json"),
            stress=digest(old / "cut-stress.json"),
            har=digest(har),
            points=points(),
            archive=digest(archive),
            trace=h.hexdigest(),
            groups=groups,
        ),
        "inputs",
    )
    expected = dict(
        schema="tfcd.entry-swap.v1",
        protocol=protocol,
        tape=info,
        paths=paths,
        order=["K48", *NAMES],
        edges=CUTS,
        fields=["step", "address", "insert", "first", "changed", "rescued", "harmed", "net"],
        directions=[[NAMES[a], NAMES[b]] for a, b in PAIRS],
        panels=panels,
    )
    check(json.loads(report.read_bytes()) == expected, "entry interventions")
    print("Verified", paths, "native paths and all adjacent swaps.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "har", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=2)
    verify(**vars(p.parse_args()))
