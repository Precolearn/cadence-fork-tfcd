"""Check ring-dependent checkpoint offsets, receipt bands, recovery windows and joint gates."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_bank_count import HOT, LEGACY, NEW, parameters, reference
from check_context_lock import ROOT, check
from check_impulse_limit import FIELDS, MATCH, compare, inspect, verify_trajectory

from tfcd.artifacts import digest, fixture

FAMILIES = ["A3x64", "A2x64", "A2x96", "F2x96", "L3x64", "L2x96"]


def classify(state, key, point, t, last, hit):
    if not t:
        return 0
    banks, width = parameters(key)
    gate = HOT + 2 * (banks + 1) + 5 * (banks * width + 24)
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
    limit = 1.0 if key[0] != "L" and slow >= 0.03 else 0.2
    if (-1 if hit else 1) * vote <= limit:
        return 0
    return 1 if slow < 0.03 else 2 + int(fast >= 1.01) + int(fast >= 1.1)


def decision(full, panels):
    arms = {}
    for key in FAMILIES:
        counts = []
        for world in ("fixed", "reversing"):

            def good(seed, kind=world, k=key):
                item = full["cells"][str(seed)][kind]
                return item["arm"][k][0] >= item["base"]["K48"]

            counts.append([sum(map(good, group)) for group in (LEGACY, NEW)])
        immediate = sum(map(sum, counts)) == 144
        delayed = []
        for p in range(4):
            table = panels[f"{key}/{p}"]["rows"]
            delayed.append(all(row["sustained"] == 4 and row["loss"] == 0 for row in table))
        arms[key] = dict(
            counts=counts, immediate=immediate, delayed=delayed, joint=immediate and all(delayed)
        )
    return dict(arms=arms, primary=arms["A2x96"]["joint"])


def verify(folder, result, workers):
    check(1 <= workers <= 8, "workers")
    tape = json.loads((folder / "bank.json").read_bytes())
    models, x, y = fixture()
    trace = hashlib.sha256()
    panels = {}
    paired = {}
    previous = {}
    sizes = {}
    count = 0
    with TemporaryDirectory() as out:
        libs = {key: reference(Path(out), key) for key in FAMILIES}
        immediate = ROOT / "research/evidence/bank-count.json"
        full = json.loads(immediate.read_bytes())
        with (
            gzip.open(folder / "bank.gz", "rb") as stream,
            ProcessPoolExecutor(max_workers=workers) as pool,
        ):
            for key in FAMILIES:
                for phase in range(4):
                    label = f"{key}/{phase}"
                    sizes[label] = []
                    rows = []
                    comparisons = []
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
                        if key == "A3x64":
                            previous[phase, i] = group
                        else:
                            comparisons.append(compare(previous[phase, i], group))
                    count += sum(j.result() for j in jobs)
                    if comparisons:
                        paired[label] = list(map(sum, zip(*comparisons, strict=True)))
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
            check(not stream.read(1) and len(previous) == 80 and count == 960, "completion")
    protocol = digest(ROOT / "research/BANK_DELAY_PROTOCOL.md")
    parent = digest(ROOT / "research/evidence/impulse-limit.json")
    check(
        tape
        == dict(
            schema="tfcd.bank-tape.v1",
            protocol=protocol,
            parent=parent,
            driver=digest(ROOT / "tools/impulse_limit.c"),
            trace=trace.hexdigest(),
            archive=digest(folder / "bank.gz"),
            counts=sizes,
        ),
        "tape",
    )
    anchor = json.loads((ROOT / "research/evidence/impulse-limit.json").read_bytes())["delayed"]
    for name, old in [("A3x64", "dual64"), ("L3x64", "fastmid")]:
        for phase in range(4):
            check(panels[f"{name}/{phase}"] == anchor[f"{old}/{phase}"], "baseline")
    gates = decision(full, panels)
    check(
        result
        == dict(
            schema="tfcd.bank-delay.v1",
            protocol=protocol,
            parent=parent,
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
    p.add_argument("report", type=Path)
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    verify(opt.folder, json.loads(opt.report.read_bytes()), opt.workers)
    print(
        "Verified sealed checkpoint controls, adaptive schedules and 960 independent delayed API replays."
    )
