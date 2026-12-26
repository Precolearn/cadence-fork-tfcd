"""Cross-check each selected point on every historical draw, new order and adversarial family."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_context_lock import ROOT, check
from check_cut_cache import verify_shift
from check_cut_elimination import verify as ranges
from check_followup_immediate import HELD, PLAN, PRIOR, SEEDS, STARTS, points, source
from check_margin_immediate import BASIS
from check_policy_check import anchored
from check_switch_sealed import compile_sealed
from check_write_reasons import family
from context_lock_build import build

from tfcd.artifacts import digest

WORLDS = ("fixed", "reversing")


def panel(data, keys, world):
    result = []
    for s in SEEDS:
        row = data["cells"][str(s)][world]
        scores = [sum(col) for col in zip(*row["paired"], strict=True)]
        totals = scores[:3]
        for key, score in zip(keys, scores[3:], strict=True):
            check(row["arm"][key][0] == score, "arm")
            totals.extend(row["arm"][key][:3])
        result.append(totals)
    return result


def grading(data, key, idx, rows, baseline):
    found = {}
    passed = True
    for name, seeds in (("history", STARTS), ("held", HELD)):
        found[name] = {}
        for w in WORLDS:
            raw = [data["cells"][str(s)][w] for s in seeds]
            view = {}
            for j, k in enumerate(BASIS):
                gaps = [sum(z[idx] - z[j] for z in record["paired"]) for record in raw]
                view[k] = [sum(gaps), min(gaps), sum(v < 0 for v in gaps), seeds[gaps.index(min(gaps))]]
            passed = passed and view["K48"][1] >= 0
            view["work"] = [sum(entry["arm"][key][n] for entry in raw) for n in range(3)]
            found[name][w] = view
    normal = [cur["normal"][4] - ref["normal"][4] for cur, ref in zip(rows, baseline, strict=True)]
    failed = sum(bool(j["failed"]) for j in rows)
    stages = list(map(sum, zip(*(row["stages"] for row in rows), strict=True)))
    return dict(
        comparisons=found,
        clean_min=min(normal),
        lower=sum(d < 0 for d in normal),
        failed=failed,
        stages=stages,
        paths=sum(v["paths"] for v in rows),
        eligible=bool(passed and min(normal) >= 0 and not failed),
    )


def read_group(tape):
    first = tape.read(850)
    check(len(first) == 850, "request")
    n = int.from_bytes(first[85:170], "little").bit_count()
    check(n >= 218, "schedule")
    blob = first + tape.read(n * 850)
    check(len(blob) == 850 * (n + 1), "trajectory count")
    return n, blob


def verify(folder, immediate, challenge, report, split, cuts, har, workers):
    check(1 <= workers <= 8, "workers")
    keys = list(points())
    book = json.loads(report.read_bytes())
    data = json.loads(immediate.read_bytes())
    check(data["points"] == points() and data["order"] == BASIS + keys, "representatives")
    ranges(cuts, har, PRIOR, followup=data)
    old = json.loads((ROOT / "research/evidence/write-reasons.json").read_bytes())["late"]["m7"]
    shifted = {}
    built = {}
    path = folder / "paths.gz"
    measures = {w: panel(data, keys, w) for w in WORLDS}
    grades = {}
    families = {}
    counts = {}
    follow = {}
    chain = hashlib.sha256()
    checked = 0
    with (
        gzip.open(path, "rb") as tape,
        TemporaryDirectory() as d,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for index, key in enumerate(keys, 3):
            lib = build(Path(d) / key, *source(key))
            compile_sealed(Path(d) / key, lib)
            built[key] = lib
            jobs = []
            counts[key] = []
            for idx in range(81):
                n, blob = read_group(tape)
                first = blob[:850]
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
            for row, _, _, num in pool.map(partial(family, trace_reasons=False), jobs):
                group.append(row)
                checked += num
            check(book["late"][key] == group, "result " + key)
            families[key] = group
            grades[key] = grading(data, key, index, group, old)
            current = challenge / (key + ".gz")
            if grades[key]["eligible"]:
                follow[key], extra = verify_shift(current, key, lib)
                checked += extra
            else:
                check(not current.exists(), "ineligible challenge")
            print(key, checked, grades[key]["paths"], flush=True)
        check(not tape.read(1), "extra group")
        anchored(split, har, built, shifted, points={k: (v[0], v[3]) for k, v in points().items()})
    meta = dict(
        schema="tfcd.followup-late.v1",
        protocol=digest(PLAN),
        parent=digest(PRIOR),
        points=points(),
        counts=counts,
        trace=chain.hexdigest(),
        archive=digest(path),
    )
    check(meta == json.loads((folder / "masks.json").read_bytes()), "input")
    expected = dict(
        schema="tfcd.cut-followup.v1",
        protocol=digest(PLAN),
        parent=digest(PRIOR),
        tape=meta,
        immediate=digest(immediate),
        order=BASIS + keys,
        fields=["correct", "changes", "writes"],
        starts=SEEDS,
        now=measures,
        late=families,
        graded=grades,
        challenge=follow,
    )
    check(book == expected, "independent scores and grades")
    print(
        "Verified",
        sum(r["paths"] for r in grades.values()) + sum(e["paths"] for e in follow.values()),
        "ledgers and",
        checked,
        "sealed paths.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "immediate", "challenge", "report", "split", "cuts", "har"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    verify(**vars(opt))
