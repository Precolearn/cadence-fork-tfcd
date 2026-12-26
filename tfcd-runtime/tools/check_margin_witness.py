"""Verify the threshold exclusion from public checkpoints, delayed receipts and closed intervals."""

import argparse
import ctypes as ct
import hashlib
import json
import math
import struct
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise, product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import sources
from check_bank_count import HOT, nearest, samples
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_double_receipt import durations
from check_expiry import Host
from check_impulse_limit import unpack, verify_trajectory
from check_margin_grid import classify
from context_lock_build import build

from tfcd.artifacts import digest, fixture
from tfcd.session import native

FRAME = (0.2, 1.0, 1.01, 1.1)
GATE = HOT + 3 * 2 + 5 * (2 * 96 + 24)
LINK = ROOT / "research/evidence/margin-grid.json"
CASES = [
    (1.0, 1.1, 10, 420),
    (0.8, 1.01, 19, 300),
    (1.0, 1.01, 19, 300),
    (0.8, 1.0595, 10, 420),
    (0.8, 1.0595000000000014, 10, 420),
]
SEEDS = ("20200", "2027052501")
# This test-only variant has no observer. One process, one caller and one constant
# pair for a complete replay. Neither a live session nor a release build loads it.
CONFIG = """
use core::sync::atomic::{AtomicU64,Ordering::SeqCst};
static PAIR:[AtomicU64;2] = [AtomicU64::new(0),AtomicU64::new(0)];
#[no_mangle]
pub extern "C" fn audit_pair(index:usize, bits:u64) {
    if let Some(slot)=PAIR.get(index) {slot.store(bits,SeqCst);}
}
fn cutoff(index:usize) -> f64 {f64::from_bits(PAIR[index].load(SeqCst))}
"""


def rebuild(folder):
    code, control = sources("dual64")
    for left, right in [
        ("Hot<64>; 3", "Hot<96>; 2"),
        ("Hot::ZERO; 3", "Hot::ZERO; 2"),
        ("self.count < 3", "self.count < 2"),
        ("&mut self.context, 2", "&mut self.context, 1"),
        ("&mut self.count, 3", "&mut self.count, 2"),
        (
            "let limit = if self.slow < 0.03 { 0.2 } else { 1.0 };",
            "let limit = if self.slow < 0.03 { 0.2 } else { cutoff(0) };",
        ),
        ("self.fast >= 1.1", "self.fast >= cutoff(1)"),
    ]:
        check(code.count(left) == 1, "source layout")
        code = code.replace(left, right)
    return build(folder / "unobserved", code + CONFIG, control)


def number(raw):
    check(isinstance(raw, str) and len(raw) == 16, "encoded value")
    (v,) = struct.unpack(">d", bytes.fromhex(raw))
    check(math.isfinite(v) and v > 0 and raw == struct.pack(">d", v).hex(), "threshold")
    return v


def region(raw, frame=FRAME):
    a, b, c, d = map(number, raw)
    check(frame[0] <= a <= b <= frame[1] and frame[2] <= c <= d <= frame[3], "domain")
    return a, b, c, d


def configure(lib, m, f):
    check(FRAME[0] <= m <= FRAME[1] and FRAME[2] <= f <= FRAME[3], "control")
    lib.audit_pair.argtypes = [ct.c_size_t, ct.c_uint64]
    lib.audit_pair.restype = None
    for k, z in enumerate((m, f)):
        lib.audit_pair(k, struct.unpack(">Q", struct.pack(">d", z))[0])


def up(x):
    return math.nextafter(x, math.inf)


def constrain(bounds, m, f, slow, fast, signed):
    check(math.isfinite(slow) and math.isfinite(fast) and math.isfinite(signed), "finite")
    if slow < 0.03:
        return
    if signed <= m:
        bounds[0] = max(bounds[0], signed)
        return
    bounds[1] = min(bounds[1], math.nextafter(signed, -math.inf))
    if fast < f:
        bounds[2] = max(bounds[2], up(fast))
    else:
        bounds[3] = min(bounds[3], fast)


def observe(bounds, m, f, wire, t, action, correct, point):
    # t=0 cannot yet be sealed to wire. The initial gate is cold, no prior
    # reward, no positive votes and stimulus .96. Neither threshold is used.
    if t == 0:
        return
    words = np.frombuffer(wire, dtype="<u8")
    v = words.view("<f8")
    offset = GATE + 6
    check(
        words[0] == 0x5446434400050002
        and words[1] == t + 1
        and words[5] == action
        and words[offset + 22] == t
        and (v[offset + 16 : offset + 20] == point).all(),
        "checkpoint time",
    )
    vote = v[offset + 20 + action]
    constrain(bounds, m, f, v[GATE + 5], v[GATE + 4], -vote if correct else vote)


def paired_ledger(paths, y, site):
    check(paths.shape == (2, 7, 680) and paths[0, 1, site], "real request")
    for column in (0, 1):
        check(np.array_equal(paths[0, column, : site + 5], paths[1, column, : site + 5]), "early fault")
    for r, (sent, asked, _, write, again, reward, paid) in enumerate(paths):
        available = asked.copy()
        available[676:] = False
        if r:
            available[site] = False
        correct = sent == y
        check(
            np.array_equal(reward, available & correct)
            and not (again & ~available).any()
            and np.array_equal(write, available & (sent == again))
            and np.array_equal(paid, write & correct),
            "receipt",
        )
        scheduled = (np.arange(680) < 64) | (np.arange(680) % 4 == 0)
        for j in np.flatnonzero(available & ~correct):
            scheduled[j + 5 : j + 7] = True
        check(np.array_equal(asked, scheduled), "request clock")


def failure(paths, y, hold):
    times, slips, _ = durations(paths[:, 0] == y)
    held = (paths[:, 2] == hold).sum(1)
    bad = np.any((times == 0) | (times > 42) | (slips > 0), axis=1)
    check(not bad[0] and (bad[1] or held[1] < held[0]), "no counterexample")
    return held.tolist()


def trace_at(lib, job, m, f):
    configure(lib, m, f)
    box = list(FRAME)
    trace = hashlib.sha256()

    def meter(state, tag, point, t, last, correct):
        observe(box, m, f, state, t, last, correct, point)
        if t:
            trace.update(state)
        return classify(state, tag, point, t, last, correct)

    verify_trajectory(job, meter)
    return tuple(box), trace.digest()


def delayed(path, rows, grid):
    lib = native(path)
    models, x, y = fixture()
    areas = []
    for row, (m, f, i, site) in zip(rows, CASES, strict=True):
        key = "10/110" if m == 1.0 else "8/101"
        name = "10/101" if (m, f) == (1.0, 1.01) else key
        check(
            tuple(map(number, row["at"])) == (m, f)
            and row["model"] == i
            and row["site"] == site
            and row["grid"] == (name if f in (1.1, 1.01) else None),
            "specimen",
        )
        pair = [bytes.fromhex(a) for a in row["pair"]]
        check(len(pair) == 2 and all(len(p) == 850 for p in pair), "record")
        paths, _ = unpack(b"".join(pair))
        paired_ledger(paths, y[i], site)
        frozen = x[(i + 10) % 20]
        earned = failure(paths, y[i], frozen[:, 1] > frozen[:, 0])
        check(earned == row["held"], "hold")
        if row["grid"]:
            check(grid["delayed"][name + "/0"]["rows"][i]["clean"][4] == earned[0], "clean control")
        bounds = []
        for bad, raw, attr in zip((-1, site), pair, ("clean", "fault"), strict=True):
            job = (key, path, models[i], x[i], frozen, raw, bad)
            box, trace = trace_at(lib, job, m, f)
            check(box == region(row[attr]), "delayed envelope")
            for a, b in set(product(box[:2], box[2:])) - {(m, f)}:
                check(trace_at(lib, job, a, b) == (box, trace), "delayed corner")
            bounds.append(box)
        both = tuple(op(a, b) for op, a, b in zip((max, min, max, min), *bounds, strict=True))
        check(both == region(row["both"]), "joint")
        areas.append(both)
    return areas


def replay(job):
    path, model, x, y, control, domain, group = job
    lib = native(path)
    benchmark = int((nearest(x, y, 48) == y[60:]).sum())
    check(benchmark == control, "independent K48")
    checked = []
    for *raw, delta, sig in group:
        box = region(raw, domain)
        # The primary search starts at the lower left of uncovered fragments.
        m, f = box[1], box[3]
        configure(lib, m, f)
        host = Host(lib, model, x, y)
        bounds = list(domain)
        last = None
        actions = bytearray()
        for t, point in enumerate(x):
            host.next(t, last, "timely")
            last = host.frame[11]
            actions.append(last)
            if 0 < t < 679:
                observe(bounds, m, f, host.state(), t, last, last == y[t], point)
        check(tuple(bounds) == box, "immediate envelope")
        check(hashlib.sha256(actions).hexdigest() == sig, "immediate actions")
        change = int((np.frombuffer(actions, dtype="u1")[60:] == y[60:]).sum()) - benchmark
        check(type(delta) is int and change == delta, "score")
        checked.append((*box, change))
    return checked


def cover(boxes, domain):
    # Check every vertical strip. Projections onto single axes can hide a one-point hole.
    for left in {domain[0], *(up(r) for _, r, _, _ in boxes if r < domain[1])}:
        edge = domain[2]
        for lo, hi in sorted((c, d) for a, b, c, d in boxes if a <= left <= b):
            check(lo <= edge, "unexplained point")
            edge = max(edge, up(hi))
        check(edge > domain[3], "open edge")


def sweep(groups, domain):
    rows = [item for group in groups for item in group]
    xs = sorted({edge for a, b, _, _, _ in rows for edge in (a, up(b))})
    ys = sorted({edge for _, _, c, d, _ in rows for edge in (c, up(d))})
    check(
        xs
        and ys
        and (xs[0], xs[-1], ys[0], ys[-1]) == (domain[0], up(domain[1]), domain[2], up(domain[3])),
        "extent",
    )
    live = 0
    low, high = math.inf, -math.inf
    previous = {}
    tiles = []
    for x, stop in pairwise(xs):
        events = Counter()
        for group in groups:
            edge = domain[2]
            for c, d, delta in sorted((c, d, v) for a, b, c, d, v in group if a <= x <= b):
                check(c == edge, "path gap or overlap")
                edge = up(d)
                events[c] += delta
                events[edge] -= delta
            check(edge == up(domain[3]), "incomplete path")
        current = {}
        total = 0
        start = None
        for y in ys:
            total += events[y]
            if y < ys[-1]:
                low = min(low, total)
                high = max(high, total)
            if total >= 0 and y < ys[-1]:
                live += 1
                if start is None:
                    start = y
            elif start is not None:
                pos = previous.get((start, y))
                last = math.nextafter(stop, -math.inf)
                if pos is None:
                    pos = len(tiles)
                    tiles.append([x, last, start, math.nextafter(y, -math.inf)])
                else:
                    tiles[pos][1] = last
                current[start, y] = pos
                start = None
        check(total == 0, "unbalanced events")
        previous = current
    return [len(xs) - 1, len(ys) - 1], low, high, live, list(map(tuple, tiles))


def disjoint(first, second):
    return all(b < e or h < c or j < a or d < g for a, b, c, d in first for e, j, g, h in second)


def verify(har, report, grid, workers):
    check(1 <= workers <= 8, "workers")
    book = json.loads(report.read_bytes())
    parent = json.loads(grid.read_bytes())
    check(
        book["schema"] == "tfcd.margin-witness.v1"
        and book["har"] == digest(har) == parent["har"]
        and book["parent"]
        == digest(grid)
        == "b06eaa01d5260f6ee13ecbd929396c596d55791b7d04276d552eeb5493d53881"
        and book["protocol"] == digest(ROOT / "research/MARGIN_WITNESS_PROTOCOL.md")
        and book["driver"] == digest(ROOT / "tools/margin_witness.c")
        and region(book["scope"]) == FRAME
        and set(book["immediate"]) == set(SEEDS),
        "identity",
    )
    inputs = read(har)[0]
    models = fixture()[0]
    domain = region(book["remainder"])
    candidates = []
    count = 0
    with TemporaryDirectory() as temp:
        path = rebuild(Path(temp))
        excluded = delayed(path, book["delayed"], parent)
        cover([*excluded, domain], FRAME)
        print("delayed pairs", len(excluded), flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for seed in SEEDS:
                prior = parent["now"]["cells"][seed]
                ref = prior["reversing"]["paired"]
                row = book["immediate"][seed]
                jobs = []
                for model, (x, truth, sig), base, drawing, cells in zip(
                    models, samples(inputs, int(seed)), ref, prior["inputs"], row["paths"], strict=True
                ):
                    check(drawing == sig and 1 <= len(cells) <= 500, "sample")
                    y = truth.copy()
                    y[160:300] ^= 1
                    y[420:560] ^= 1
                    jobs.append((path, model, x, y, base[0], domain, cells))
                groups = []
                for group in pool.map(replay, jobs):
                    groups.append(group)
                    count += len(group)
                    print(seed, len(groups), count, flush=True)
                check(len(groups) == 20, "all founders")
                dims, low, high, live, tiles = sweep(groups, domain)
                check(
                    dims == row["dimensions"]
                    and low == row["minimum"]
                    and high == row["maximum"]
                    and live == row["viable"]
                    and tiles == [region(t, domain) for t in row["tiles"]],
                    "sweep",
                )
                candidates.append(tiles)
    check(
        disjoint(*candidates) and book["excluded"] is True and book["unresolved"] == [],
        "unresolved threshold",
    )
    print("Verified", count, "immediate paths and the two-dimensional exclusion.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--grid", type=Path, default=LINK)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    verify(args.har, args.report, args.grid, args.workers)
