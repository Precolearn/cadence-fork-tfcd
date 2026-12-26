"""Cross-check anchored paths, frozen scores, full delayed ledgers and sealed reissues."""

import argparse
import gzip
import hashlib
import json
import struct
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_bank_count import samples
from check_cohort_alarm import read
from check_context_lock import check
from check_expiry import Host
from check_margin_immediate import BASIS
from check_negative_split import NAMES, batches
from check_policy_immediate import PANEL, PLAN, POLICIES, PRIOR, STARTS, panel, settings, source
from check_switch_sealed import compile_sealed
from check_write_reasons import aggregate, family
from context_lock_build import build

from tfcd.artifacts import digest, fixture
from tfcd.session import native


def anchored(split, har, paths, book, *, points=None):
    """Match every bit of the chosen split at the original 40+2 challenges."""
    info = json.loads((split / "counts.json").read_bytes())
    parent = json.loads(PANEL.read_bytes())
    check(
        parent["meta"] == info
        and digest(har) == info["har"]
        and digest(split / "branches.gz") == info["archive"],
        "split",
    )
    draws = list(samples(read(har)[0], 2027072101))
    models = fixture()[0]
    libs = {k: native(path) for k, path in paths.items()}
    rule = {}
    if points is None:
        points = {name: (panel(name), 0.0 if val is None else val) for name, val in settings().items()}
    check(set(paths) == set(book) == set(points), "anchor keys")
    for name, (label, val) in points.items():
        t, mode = label.split("/")
        rule.setdefault(bytes([int(t), NAMES.index(mode)]), []).append((name, val))
    for idx, raw in enumerate(batches(split, info)):
        chosen = {}
        for part in raw:
            if part[:2] not in rule:
                continue
            a, b = struct.unpack("<dd", part[-24:-8])
            for key, cut in rule[part[:2]]:
                if a <= cut < b:
                    check(key not in chosen, "duplicate choice")
                    chosen[key] = part[2:-25]
        check(set(chosen) == set(points), "missing choice")
        if idx < 2:
            for key, v in chosen.items():
                check(book[key][idx] == v, "delayed bytes")
            continue
        pos, w = divmod(idx - 2, 2)
        x, y, _ = draws[pos]
        target = y.copy()
        if w:
            target[160:300] ^= 1
            target[420:560] ^= 1
        for key, raw in chosen.items():
            host = Host(libs[key], models[pos], x, target)
            value = 0
            last = None
            for t in range(680):
                host.next(t, last, "timely")
                last = int(host.frame[11])
                value += last << t
            check(value.to_bytes(85, "little") == raw, "instant bytes")


def pairing(data, key, idx, old, rows):
    margins = {}
    clean = {}
    for w in ("fixed", "reversing"):
        current = [data["cells"][str(seed)][w] for seed in STARTS]
        worlds = [[sum(col) for col in zip(*r["paired"], strict=True)] for r in current]
        check(all(r["arm"][key][0] == v[idx] for r, v in zip(current, worlds, strict=True)), "total")
        margins[w] = {}
        for name in [*BASIS, "m7", "n5"]:
            j = old["order"].index(name)
            diff = [r[idx] - prev[j] for r, prev in zip(worlds, old["now"][w], strict=True)]
            margins[w][name] = [
                sum(diff),
                min(diff),
                sum(d < 0 for d in diff),
                STARTS[diff.index(min(diff))],
            ]
    for name in ["m7", "n5"]:
        values = [a["normal"][4] - b["normal"][4] for a, b in zip(rows, old["late"][name], strict=True)]
        clean[name] = [sum(values), min(values), sum(d < 0 for d in values)]
    return dict(**aggregate(rows, old["late"]["m7"], margins), normal=clean)


def verify(folder, immediate, report, workers, split, har):
    old = json.loads(PRIOR.read_bytes())
    shifted = {}
    built = {}
    check(1 <= workers <= 8, "worker limit")
    book = json.loads(report.read_bytes())
    prior = json.loads(immediate.read_bytes())
    meta = json.loads((folder / "masks.json").read_bytes())
    path = folder / "paths.gz"
    check(meta["archive"] == digest(path), "archive")
    measures = {
        w: [
            [sum(column) for column in zip(*prior["cells"][str(s)][w]["paired"], strict=True)]
            for s in STARTS
        ]
        for w in ("fixed", "reversing")
    }
    grades = {}
    families = {}
    counts = {}
    answers = {}
    chain = hashlib.sha256()
    checked = 0
    with (
        gzip.open(path, "rb") as tape,
        TemporaryDirectory() as d,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for index, key in enumerate(POLICIES, 3):
            lib = build(Path(d) / key, *source(key))
            compile_sealed(Path(d) / key, lib)
            built[key] = lib
            jobs = []
            counts[key] = []
            for idx in range(81):
                first = tape.read(850)
                n = int.from_bytes(first[85:170], "little").bit_count()
                check(n >= 218 and len(first) == 850, "request")
                blob = first + tape.read(850 * n)
                check(len(blob) == 850 * (n + 1), "trajectory count")
                if idx == 80:
                    sites = np.flatnonzero(
                        np.unpackbits(np.frombuffer(first[85:170], "u1"), bitorder="little")
                    ).tolist()
                    j = 850 * (sites.index(8) + 1)
                    shifted[key] = [first[:595], blob[j : j + 595]]
                jobs.append((key, lib, idx, blob))
                chain.update(blob)
                counts[key].append(n)
            group = []
            for row, hit, _, num in pool.map(partial(family, trace_reasons=False), jobs):
                group.append(row)
                checked += num
                if len(group) == 81:
                    answers[key] = hit
            check(book["late"][key] == group, "result " + key)
            families[key] = group
            grades[key] = pairing(prior, key, index, old, group)
            print(key, checked, grades[key]["paths"], flush=True)
        check(not tape.read(1), "trailing rows")
        anchored(split, har, built, shifted)
    check(
        meta
        == dict(
            schema="tfcd.policy-late.v1",
            protocol=digest(PLAN),
            parent=digest(PRIOR),
            settings=settings(),
            counts=counts,
            trace=chain.hexdigest(),
            archive=digest(path),
        ),
        "input",
    )
    passing = [k for k, v in grades.items() if v["joint"]]
    expected = dict(
        schema="tfcd.policy-check.v1",
        protocol=digest(PLAN),
        parent=digest(PRIOR),
        split=digest(PANEL),
        tape=meta,
        immediate=digest(immediate),
        order=[*BASIS, *POLICIES],
        starts=STARTS,
        now=measures,
        late=families,
        graded=dict(arms=grades, passing=passing, primary="local5"),
        held621=answers,
    )
    check(book == expected, "independent entries, measurements and grades")
    print("Verified", sum(g["paths"] for g in grades.values()), "ledgers and", checked, "sealed paths.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("immediate", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("split", type=Path)
    p.add_argument("har", type=Path)
    args = p.parse_args()
    verify(args.folder, args.immediate, args.report, args.workers, args.split, args.har)
