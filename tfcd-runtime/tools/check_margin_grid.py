"""Audit the two-threshold grid, including failures found only after apparently timely recovery."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_bank_count import HOT, LEGACY, NEW
from check_context_lock import ROOT, check
from check_impulse_limit import FIELDS, MATCH, compare, inspect, verify_trajectory
from check_margin_immediate import HELD, MODES, parameters, plain

from tfcd.artifacts import digest, fixture

FAMILIES = MODES
TRUST = "10/110"


def classify(state, key, point, t, last, hit):
    if not t:
        return 0
    gate = HOT + 6 + 5 * 216
    offset = gate + 6
    words = np.frombuffer(state, dtype="<u8")
    check(
        len(words) > offset + 22
        and words[0] == 0x5446434400050002
        and words[1] == t + 1
        and words[5] == last,
        "header",
    )
    v = words.view("<f8")
    check(np.array_equal(v[offset + 16 : offset + 20], point) and words[offset + 22] == t, "alignment")
    fast, slow = v[gate + 4 : gate + 6]
    vote = v[offset + 20 + last]
    limit = float(parameters(key)[0]) if slow >= 0.03 else 0.2
    if (-1 if hit else 1) * vote <= limit:
        return 0
    return 1 if slow < 0.03 else 2 + int(fast >= 1.01) + int(fast >= 1.1)


def decision(full, panels):
    arms = {}
    passing = []
    for key in FAMILIES:
        margins = {}
        for ref in ("K48", "K96"):
            values = []
            for world in ("fixed", "reversing"):
                for group in (LEGACY + NEW, HELD):
                    scores = []
                    for seed in group:
                        paired = full["cells"][str(seed)][world]["paired"]
                        ref_i, method = full["order"].index(ref), full["order"].index(key)
                        scores.append(sum(item[method] - item[ref_i] for item in paired))
                    values.append([sum(scores), min(scores), sum(z < 0 for z in scores)])
            margins[ref] = values
        passed = all(z[1] >= 0 for z in margins["K48"])
        delayed = []
        for p in range(4):
            table = panels[f"{key}/{p}"]["rows"]
            delayed.append(all(row["sustained"] == 4 and row["loss"] == 0 for row in table))
        joint = passed and all(delayed)
        if joint:
            passing.append(key)
        arms[key] = dict(
            margins=margins,
            immediate=passed,
            delayed=delayed,
            joint=joint,
            strong=joint and min(r[1] for r in margins["K96"]) >= 0,
        )
    neighbors = []
    for k in passing:
        n, s = map(int, k.split("/"))
        if f"{n - 2}/{s}" in passing and f"{n + 2}/{s}" in passing:
            neighbors.append(k)
    return dict(arms=arms, primary=arms["6/101"]["joint"], passing=passing, interior=neighbors)


def verify(folder, immediate, result, workers):
    check(1 <= workers <= 8, "workers")
    tape = json.loads((folder / "grid.json").read_bytes())
    models, x, y = fixture()
    trace = hashlib.sha256()
    panels = {}
    paired = {}
    previous = {}
    sizes = {}
    count = 0
    with TemporaryDirectory() as out:
        libs = {key: plain(Path(out), key) for key in FAMILIES}
        full = json.loads(immediate.read_bytes())
        with (
            gzip.open(folder / "grid.gz", "rb") as stream,
            ProcessPoolExecutor(max_workers=workers) as pool,
        ):
            for key in FAMILIES:
                for phase in range(4):
                    label = f"{key}/{phase}"
                    sizes[label] = []
                    rows = []
                    groups = []
                    jobs = []
                    for i in range(20):
                        first = stream.read(850)
                        n = np.unpackbits(np.frombuffer(first[85:170], "u1")).sum()
                        raw = first + stream.read(850 * int(n))
                        sizes[label].append(int(n))
                        trace.update(raw)
                        hold = x[(i + 10) % 20]
                        target = (hold[:, 1] > hold[:, 0]).astype(int)
                        row, group, tests = inspect(raw, i, phase, y[i], target)
                        check(row == result["delayed"][label]["rows"][i], label + str(i))
                        rows.append(row)
                        for block, bad in tests:
                            jobs.append(
                                pool.submit(
                                    verify_trajectory,
                                    (key, libs[key], models[i], x[i], hold, block, bad),
                                    classify,
                                )
                            )
                        groups.append(group)
                    count += sum(j.result() for j in jobs)
                    previous[key, phase] = groups
                    if (TRUST, phase) in previous:
                        for other in FAMILIES:
                            if other == TRUST or (other, phase) not in previous:
                                continue
                            target = previous.pop((other, phase))
                            comparisons = [
                                compare(previous[TRUST, phase][j], v) for j, v in enumerate(target)
                            ]
                            paired[f"{other}/{phase}"] = list(map(sum, zip(*comparisons, strict=True)))
                    totals = {}
                    for k in ("fault", "clean"):
                        totals[k] = list(map(sum, zip(*(r[k] for r in rows), strict=True)))
                    for k in ("robust", "sustained", "slowest", "never", "loss", "failed"):
                        func = max if k in ("slowest", "loss") else sum
                        totals[k] = func(r[k] for r in rows)
                    panels[label] = dict(
                        **totals,
                        passed=all(r["sustained"] == 4 and r["loss"] == 0 for r in rows),
                        rows=rows,
                    )
                    check(panels[label] == result["delayed"][label], label)
                    print(label, count, flush=True)
            check(
                not stream.read(1) and len(previous) == 4 and len(paired) == 36 and count == 1600,
                "completion",
            )
    protocol = digest(ROOT / "research/MARGIN_GRID_PROTOCOL.md")
    parent = digest(ROOT / "research/evidence/bank-delay.json")
    check(
        tape
        == dict(
            schema="tfcd.margin-tape.v1",
            protocol=protocol,
            parent=parent,
            driver=digest(ROOT / "tools/impulse_limit.c"),
            trace=trace.hexdigest(),
            archive=digest(folder / "grid.gz"),
            counts=sizes,
        ),
        "tape",
    )
    anchor = json.loads((ROOT / "research/evidence/bank-delay.json").read_bytes())["delayed"]
    for name, old in [("2/101", "L2x96"), ("10/110", "A2x96")]:
        for phase in range(4):
            check(panels[f"{name}/{phase}"] == anchor[f"{old}/{phase}"], "baseline")
    gates = decision(full, panels)
    check(
        result
        == dict(
            schema="tfcd.margin-grid.v1",
            protocol=protocol,
            parent=parent,
            har=full["har"],
            now=full,
            immediate=digest(immediate),
            tape=tape,
            fields=FIELDS,
            pairs=MATCH,
            order=FAMILIES,
            delayed=panels,
            matched=paired,
            gates=gates,
        ),
        "report",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("immediate", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    verify(opt.folder, opt.immediate, json.loads(opt.report.read_bytes()), opt.workers)
    print(
        "Verified sealed checkpoint controls, adaptive schedules and 1,600 independent delayed API replays."
    )
