"""Recompute every immediate switch interval from the upper end, without an observer."""

import argparse
import gzip
import hashlib
import json
import math
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_bank_count import nearest, samples
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_expiry import Host
from check_margin_witness import CONFIG, GATE, configure
from check_roles_immediate import BASES, FRESH, actor_source
from context_lock_build import build

from tfcd.artifacts import digest, fixture
from tfcd.session import native

ORDER = BASES + FRESH
ORIGINAL = ROOT / "research/evidence/conflict-roles.json"
LIMIT = math.nextafter(1.0, math.inf)
ENTRY = struct.Struct("<dd85s")


def fixed_source(value):
    code, control = actor_source("LHH")
    old = "if wrong && (self.fast >= 1.01 || self.slow < 0.03) {"
    low = "let boundary = if self.slow < 0.03 { 0.2 } else { VALUE };"
    test = "let crosses = if reward { self.last_votes[a] < -boundary } else { self.last_votes[a] > boundary };"
    replacement = "cutoff(0)" if value is None else repr(value)
    check(code.count(old) == 1, "single switch site")
    code = code.replace(
        old, "\n".join([low.replace("VALUE", replacement), test, old.replace("wrong", "crosses")])
    )
    return code + (CONFIG if value is None else ""), control


def new_actor(folder, value=None):
    return build(folder, *fixed_source(value))


def tighten(bounds, cutoff, wire, t, last, reward, point):
    words = np.frombuffer(wire, dtype="<u8")
    values = words.view("<f8")
    k = GATE + 6
    check(
        words[0] == 0x5446434400050002
        and words[1] == t + 1
        and words[5] == last
        and words[k + 22] == t
        and (values[k + 16 : k + 20] == point).all(),
        "checkpoint stamp",
    )
    fast, slow = values[GATE + 4 : GATE + 6]
    vote = values[k + 20 + last]
    signed = -vote if reward else vote
    check(math.isfinite(fast) and math.isfinite(slow) and math.isfinite(vote), "number")
    if slow >= 0.03 and fast >= 1.01:
        if signed > cutoff:
            bounds[1] = min(bounds[1], signed)
        else:
            bounds[0] = max(bounds[0], signed)


def replay_one(lib, m, x, y, lo, hi, packed):
    cut = math.nextafter(hi, -math.inf)
    configure(lib, cut, 1.01)
    host = Host(lib, m, x, y)
    bounds = [0.2, LIMIT]
    last = None
    correct = 0
    for t, point in enumerate(x):
        host.next(t, last, "timely")
        last = host.frame[11]
        check(last == ((packed[t // 8] >> (t % 8)) & 1), "distinct actions")
        if 0 < t < 679:
            tighten(bounds, cut, host.state(), t, last, last == y[t], point)
        if t >= 60 and last == y[t]:
            correct += 1
    check(bounds == [lo, hi], "exact interval")
    return correct


def replay_batch(job):
    path, data, seed, prior, raw, anchors = job
    lib = native(path)
    ptr = 0
    for i, (model, (x, plain, mark)) in enumerate(zip(fixture()[0], samples(data, seed), strict=True)):
        check(mark == prior["inputs"][i], "order")
        for world in ["fixed", "reversing"]:
            y = plain.copy()
            if world == "reversing":
                y ^= np.isin(np.arange(680), np.r_[160:300, 420:560])
            row = prior[world]["paired"][i]
            for j, length in enumerate([48, 96]):
                check(int((nearest(x, y, length) == y[60:]).sum()) == row[j], "control")
            left = 0.2
            while left <= 1.0:
                lo, hi, packed = ENTRY.unpack_from(raw, ptr)
                ptr += ENTRY.size
                check(lo == left and lo < hi <= LIMIT, "adjacent")
                score = replay_one(lib, model, x, y, lo, hi, packed)
                for point, index in anchors:
                    if lo <= point < hi:
                        check(score == row[index], "paired control")
                left = hi
    check(ptr == len(raw), "order length")
    return len(raw) // ENTRY.size


def verify(har, folder, workers, prior=ORIGINAL):
    early = json.loads(prior.read_bytes())["now"]
    verify_orders(har, folder, workers, early, ORDER, [(0.2, 5), (1.0, 6)])


def verify_orders(har, folder, workers, early, order, anchors):
    check(1 <= workers <= 8 and anchors and all(0.2 <= v <= 1.0 for v, _ in anchors), "configuration")
    manifest = json.loads((folder / "segments.json").read_bytes())
    check(digest(har) == early["har"] == manifest["har"], "input")
    data = read(har)[0]
    summary = manifest["now"]
    trace = hashlib.sha256()
    jobs = []
    with TemporaryDirectory() as temp:
        path = new_actor(Path(temp) / "sealed")
        with gzip.open(folder / "now.gz", "rb") as f:
            for seed, n in zip(order, summary["records"], strict=True):
                block = f.read(ENTRY.size * n)
                check(len(block) == ENTRY.size * n, "truncation")
                jobs.append((path, data, seed, early["cells"][str(seed)], block, anchors))
                trace.update(block)
            check(
                not f.read(1)
                and trace.hexdigest() == summary["trace"]
                and digest(folder / "now.gz") == summary["archive"],
                "archive",
            )
        total = 0
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for seed, count in zip(order, pool.map(replay_batch, jobs), strict=True):
                total += count
                print(seed, total, flush=True)
    print("Verified", total, "intervals and both local controls on", 20 * len(order), "paired orders.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    verify(args.har, args.folder, args.workers)
