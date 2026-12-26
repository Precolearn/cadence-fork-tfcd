"""Check every ledger, paired score and grade, then reissue selected sealed paths per family."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_context_lock import check
from check_impulse_limit import unpack
from check_issued_outcome import check_ledger
from check_margin_immediate import BASIS
from check_reasons_immediate import PLAN, POLICIES, PRIOR, STARTS, source
from check_reasons_trace import reconstruct
from check_shifted_delay import LAYOUT, recover
from check_single_fault import base_mask
from check_switch_confirm import CHOICE
from check_switch_sealed import COMMAND, compare, compile_sealed
from context_lock_build import build

from tfcd.artifacts import digest, fixture

WORDS = [
    "source",
    "consumed",
    "action",
    "reward",
    "signed",
    "mode",
    "before",
    "prior_score",
    "selected",
    "score",
    "mask",
    "slot",
    "enabled",
]


def family(job, *, trace_reasons=True, layout=None):
    policy, lib, idx, raw = job
    moved = idx == 80
    p, i = (1, 17) if moved else divmod(idx, 20)
    bounds = LAYOUT[0] if moved else np.array([160, 300, 420, 560])
    if layout is not None:
        check(
            not moved and 0 <= idx < 80 and 0 <= layout < len(LAYOUT) and not trace_reasons,
            "custom layout",
        )
        bounds = LAYOUT[layout]
    mod, x, truth = fixture()
    peer = x[(i + 10) % 20]
    base = x[i, :, 1] > x[i, :, 0]
    ref = base ^ (np.searchsorted(bounds, np.arange(680), side="right") % 2 == 1)
    check(layout is not None or moved or np.array_equal(ref, truth[i]), "standard cuts")
    table, _ = unpack(raw)
    faults = check_ledger(table, ref, p, i, "matched")[0]
    answer, asked, held, used = table.transpose(1, 0, 2)[:4]
    times, slip = recover(answer, base, bounds[None, :])
    delays = times[0].T
    keep = held == (peer[:, 1] > peer[:, 0])
    counts = keep.sum(1)
    score = (answer == ref).sum(1)
    late = np.any((delays == 0) | (delays > 42), axis=1)
    lower = counts < counts[0]
    relapse = np.any(slip[0], axis=0)
    bad = late | lower | relapse
    demo = int(np.nonzero(bad)[0][0] if bad.any() else delays.max(1).argmax())

    def entry(r):
        dips = []
        for k, start in enumerate(bounds):
            block = answer[r, start : start + 62] == ref[start : start + 62]
            dips.append(
                next(
                    (t for t in range(21, 63) if 0 < delays[r, k] < t and block[t - 20 : t].sum() <= 18),
                    0,
                )
            )
        return [
            int(faults[r]),
            int(score[r]),
            int(asked[r].sum()),
            int(used[r].sum()),
            int(counts[r]),
            *delays[r].tolist(),
            *dips,
        ]

    selected = {
        0,
        1,
        demo,
        int(counts.argmin()),
        int(score.argmin()),
        int(delays.max(1).argmax()),
        int(relapse.argmax()),
    }
    hit = None
    cases = []
    if moved and 8 in faults:
        pair = [0, faults.tolist().index(8)]
        selected.update(pair)
        hit = keep[pair, 621].astype(int).tolist()
        if trace_reasons:
            cases = [
                reconstruct(lib, policy, mod[i], x[i], peer[0], table[q], int(faults[q])) for q in pair
            ]
    if layout is not None:
        selected.update(np.flatnonzero(bad).tolist())
    indices = sorted(selected)
    commands = b"".join(COMMAND.pack(int(faults[r]) + 1, CHOICE, CHOICE, CHOICE, CHOICE) for r in indices)
    expected = [raw[850 * r : 850 * (r + 1)] for r in indices]
    compare(lib.parents[2] / "reissue", p, i, ref, base_mask(p, i, True), commands, expected)
    summary = dict(
        phase=p,
        person=i,
        cuts=bounds.tolist(),
        normal=entry(0),
        sample=entry(demo),
        stages=[int(np.count_nonzero(t)) for t in (late, lower, relapse, bad)],
        paths=len(faults),
        failed=faults[bad].tolist(),
        trace=hashlib.sha256(raw).hexdigest(),
    )
    return summary, hit, cases, len(selected)


def pairing(data, name, index):
    outcomes = {}
    for w in ("fixed", "reversing"):
        rows = [data["cells"][str(seed)][w] for seed in STARTS]
        sums = [[sum(col) for col in zip(*r["paired"], strict=True)] for r in rows]
        outcomes[w] = {}
        for j, key in enumerate([*BASIS, "m7"]):
            gap = [r[index] - r[j] for r in sums]
            outcomes[w][key] = [sum(gap), min(gap), sum(t < 0 for t in gap), STARTS[gap.index(min(gap))]]
        check(all(r["arm"][name][0] == v[index] for r, v in zip(rows, sums, strict=True)), "scores")
    return outcomes


def aggregate(rows, base, margins):
    diff = [q["normal"][4] - p["normal"][4] for q, p in zip(rows, base, strict=True)]
    totals = [sum(group) for group in zip(*(q["stages"] for q in rows), strict=True)]
    enough = all(w["K48"][1] >= 0 for w in margins.values())
    invalid = sum(bool(v["failed"]) for v in rows)
    return dict(
        margins=margins,
        immediate=enough,
        clean_min=min(diff),
        clean_lower=sum(d < 0 for d in diff),
        families=invalid,
        stages=totals,
        paths=sum(q["paths"] for q in rows),
        joint=bool(enough and not invalid and min(diff) >= 0),
    )


def verify(folder, immediate, report, workers):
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
            jobs = []
            counts[key] = []
            for idx in range(81):
                first = tape.read(850)
                n = int.from_bytes(first[85:170], "little").bit_count()
                check(n >= 218 and len(first) == 850, "request")
                blob = first + tape.read(850 * n)
                check(len(blob) == 850 * (n + 1), "trajectory count")
                jobs.append((key, lib, idx, blob))
                chain.update(blob)
                counts[key].append(n)
            group = []
            for row, hit, cases, num in pool.map(family, jobs):
                group.append(row)
                checked += num
                if len(group) == 81:
                    answers[key] = hit
                    if key == "m7":
                        probe = dict(fields=WORDS, runs=cases)
            check(book["late"][key] == group, "result " + key)
            families[key] = group
            grades[key] = aggregate(group, families["m7"], pairing(prior, key, index))
            print(key, checked, grades[key]["paths"], flush=True)
        check(not tape.read(1), "trailing rows")
    check(
        meta
        == dict(
            schema="tfcd.reasons-late.v1",
            protocol=digest(PLAN),
            parent=digest(PRIOR),
            counts=counts,
            trace=chain.hexdigest(),
            archive=digest(path),
        ),
        "input",
    )
    passing = [k for k, v in grades.items() if v["joint"]]
    expected = dict(
        schema="tfcd.write-reasons.v1",
        protocol=digest(PLAN),
        parent=digest(PRIOR),
        tape=meta,
        immediate=digest(immediate),
        order=[*BASIS, *POLICIES],
        starts=STARTS,
        now=measures,
        late=families,
        graded=dict(arms=grades, passing=passing, primary="n4"),
        held621=answers,
        probe=probe,
    )
    check(book == expected, "independent entries, measurements and grades")
    print("Verified", sum(g["paths"] for g in grades.values()), "ledgers and", checked, "sealed paths.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("immediate", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    verify(args.folder, args.immediate, args.report, args.workers)
