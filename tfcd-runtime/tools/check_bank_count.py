"""Audit bank ablations by reading sealed size and position words instead of telemetry."""

import argparse
import ctypes as ct
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import sources
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_expiry import Host
from check_live_proposal import comparators
from context_lock_build import build

from tfcd.artifacts import digest, fixture
from tfcd.session import native

MODES = [k + z for k in "AF" for z in ("3x64", "2x96", "2x64", "3x96", "1x64", "1x96", "1x192")] + [
    "L3x64",
    "L2x96",
]
BASIS = ["K48", "K64", "K96", "K192", "H"]
LEGACY = [20200, 2027012201, 2027012301, 2027012401, 2027012801, 2027012901, 2027013001, 2027013101]
NEW = list(range(2027030101, 2027036501, 100))
FIELDS = ["correct", "changes", "writes", "available", "partial", "only_controller", "only_K48"]
HOT = 9 + 4 + 256 + 256 + 8


def parameters(name):
    check(name in MODES, "arm")
    return tuple(map(int, name[1:].split("x")))


def reference(folder, name):
    n, cap = parameters(name)
    actor, control = sources("fast64" if name[0] == "L" else "dual64")
    if name[0] == "L":
        actor = actor.replace("self.fast >= 1.1", "self.fast >= 1.01")
    if name[0] == "F":
        first = actor.index("        if wrong ||")
        end = actor.index("self.hot[self.context].add", first)
        actor = actor[:first] + "        if true {\n            " + actor[end:]
    lines = []
    for line in actor.splitlines(keepends=True):
        if "hot: [Hot" in line:
            line = line.replace("64>", str(cap) + ">").replace("; 3]", f"; {n}]")
        if "self.count <" in line:
            line = line.replace("< 3", "< " + str(n))
        if "w.number(&mut self.count," in line:
            line = line.replace(", 3)", f", {n})")
        if "w.number(&mut self.context," in line:
            line = line.replace(", 2)", f", {n - 1})")
        lines.append(line)
    return build(folder / name, "".join(lines), control)


def nearest(x, y, width):
    time = np.arange(60, len(x))[:, None]
    j = time - np.arange(1, width + 1)
    costs = ((x[np.maximum(j, 0)] - x[60:, None]) ** 2).sum(2)
    costs[j < 0] = np.inf
    five = np.argsort(costs, axis=1, kind="stable")[:, :5]
    rows = np.take_along_axis(j, five, axis=1)
    check(np.all(rows >= 0) and np.all(rows < time), "neighbors in the future")
    return np.sum(y[rows], axis=1) > 2


def history(lib, name, model, x, y, home, k, mark):
    b, n = parameters(name)
    a = Host(lib, model, x, y)
    buf = (ct.c_uint64 * 8192)()
    predictions = []
    contexts = []
    fills = []
    tally = [0] * b
    indices = [HOT + j * (2 + 5 * n) for j in range(b)]
    previous = None
    for t in range(681):
        mark.update(a.next(t, previous, "timely"))
        answer, c = a.frame[11], a.frame[5]
        contexts.append(c)
        if t:
            words = lib.tfcd_checkpoint(*a.addr, buf, 8192, 0)
            check(
                0 < words <= 8192
                and buf[0] == 0x5446434400050002
                and buf[1] == t + 1
                and buf[7] == c
                and buf[5] == answer
                and c < buf[6] <= b,
                "wire",
            )
            for k0, off in enumerate(indices):
                used, tail = buf[off], buf[off + 1]
                if tail != tally[k0] % n:
                    check(c == k0, "inactive write")
                    tally[k0] += 1
                check(used == min(n, tally[k0]) and tail == tally[k0] % n, "ring layout")
            if 60 <= t < 680:
                fills.append(buf[indices[c]])
        if t < 680:
            check(home[t] == a.frame[10], "H")
            previous = answer
            predictions.append(answer)
    mark.update(hashlib.sha256(a.state()).digest())
    check(name[0] != "F" or sum(tally) == 680, "write count")
    ok = np.asarray(predictions[60:]) == y[60:]
    base = y[60:] == k
    return [
        int(ok.sum()),
        int(np.count_nonzero(np.diff(contexts))),
        sum(tally),
        sum(fills),
        620 - fills.count(n),
        int(np.sum(ok & ~base)),
        int(np.sum(base & ~ok)),
    ]


def samples(data, start):
    base, labels, _ = data
    for i in range(20):
        g = np.random.default_rng([start + i, 55])
        chosen = np.concatenate([g.choice(np.where(labels == v)[0], 340, replace=False) for v in [0, 1]])
        g.shuffle(chosen)
        check(len(set(chosen)) == 680, "sampling")
        yield base[chosen], labels[chosen], hashlib.sha256(chosen.astype("<u4").tobytes()).hexdigest()


def audit_batch(task):
    folder, start, data = task
    streams = list(samples(data, start))
    libs = {k: native(folder / k / "target/release/libtfcd_s1.so") for k in MODES}
    outcomes = {}
    for w in ["fixed", "reversing"]:
        signed = hashlib.sha256()
        paired = []
        recs = {k: [] for k in MODES}
        for m, (x, original, _) in zip(fixture()[0], streams, strict=True):
            y = original.copy()
            if w == "reversing":
                y ^= np.isin(np.arange(680), np.r_[160:300, 420:560])
            h, anchor = comparators(x, y)
            neighbors = [nearest(x, y, n) for n in [48, 64, 96, 192]]
            row = [int((a == y[60:]).sum()) for a in [*neighbors, h[60:]]]
            check(row[0] == anchor, "48")
            for k, lib in libs.items():
                observed = history(lib, k, m, x, y, h, neighbors[0], signed)
                recs[k].append(observed)
                row.append(observed[0])
            paired.append(row)
        base = dict(zip(BASIS, np.sum(np.asarray(paired)[:, :5], axis=0).tolist(), strict=True))
        arm = {k: list(map(sum, zip(*v, strict=True))) for k, v in recs.items()}
        effects = {}
        for m in ["F", "A"]:
            a, b, c, d = (arm[m + t][0] for t in ("2x96", "2x64", "3x96", "3x64"))
            effects[m] = [a - b, b - d, a - b - c + d]
        out = dict(base=base, arm=arm, paths=signed.hexdigest(), decomposition=effects, paired=paired)
        if start in LEGACY:
            out["legacy"] = [v[:2] for v in recs["A3x64"]]
        outcomes[w] = out
    return str(start), dict(
        **outcomes,
        inputs=[v[2] for v in streams],
        interaction=[
            outcomes["reversing"]["decomposition"][m][2] - outcomes["fixed"]["decomposition"][m][2]
            for m in "AF"
        ],
    )


def gates(cells):
    stats = {}
    contrasts = {}
    primary = True
    for w in ("fixed", "reversing"):
        panels = [cells[str(j)][w] for j in [*LEGACY, *NEW]]
        cols = np.asarray([[r["arm"][m][0] - r["base"]["K48"] for m in MODES] for r in panels])
        stats[w] = {
            k: [int(np.sum(col[:8] >= 0)), int(np.sum(col[8:] >= 0))]
            for k, col in zip(MODES, cols.T, strict=True)
        }
        primary &= bool(np.min(cols[:, MODES.index("A2x96")]) >= 0)
        rows = panels[8:]
        for ref in ("K48", "K96", "A1x96", "A1x192", "A3x64"):
            diffs = []
            for r in rows:
                table = dict(r["base"])
                table.update({k: v[0] for k, v in r["arm"].items()})
                diffs.append(table["A2x96"] - table[ref])
            values = np.array(diffs).reshape(8, 8).sum(1)
            lower = values.mean() - 2.365 * values.std(ddof=1) / math.sqrt(8)
            blocks = values.tolist()
            v = sum((a - b) ** 2 for j, a in enumerate(blocks) for b in blocks[j + 1 :])
            contrasts[w + "/" + ref] = [
                blocks,
                sum(blocks),
                v,
                min(blocks),
                sum(sorted(blocks)[:-1]),
                bool(lower > 0),
            ]
    return dict(
        counts=stats,
        contrasts=contrasts,
        primary=primary,
        attribution=all(v[5] for v in contrasts.values()),
    )


def verify(har, path, workers):
    check(1 <= workers <= 8, "workers")
    parent = ROOT / "research/evidence/quiet-history.json"
    old = json.loads(parent.read_bytes())
    data = read(har)[0]
    cells = {}
    seen = set()
    with TemporaryDirectory() as out:
        build_at = Path(out)
        for key in MODES:
            reference(build_at, key)
        tasks = [(build_at, s, data) for s in [*LEGACY, *NEW]]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for start, item in pool.map(audit_batch, tasks):
                seen.update(item["inputs"])
                if int(start) in LEGACY:
                    for w in ["fixed", "reversing"]:
                        known = old["full"][start + "/" + w]["rows"]
                        check(item[w]["legacy"] == [row[3][:2] for row in known], "old scorer")
                cells[start] = item
                print(start, flush=True)
    check(len(seen) == 1440, "duplicate")
    report = json.loads(path.read_bytes())
    for key in cells:
        check(cells[key] == report["cells"][key], "reconstruction " + key)
    check(
        report
        == dict(
            schema="tfcd.bank-count.v1",
            protocol=digest(ROOT / "research/BANK_COUNT_PROTOCOL.md"),
            parent=digest(parent),
            har=digest(har),
            fields=FIELDS,
            order=BASIS + MODES,
            cells=cells,
            decision=gates(cells),
        ),
        "report",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    verify(opt.har, opt.report, opt.workers)
    print(
        "Verified 1,440 input orders, 46,080 closed trajectories, sealed ring offsets and paired controls."
    )
