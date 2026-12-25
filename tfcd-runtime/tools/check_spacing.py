"""Reconstruct periodic masks from residue classes and check the full outcome matrix."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import har_eval
import numpy as np
from check_paired import FULL, SCHOOL, datasets, review, verify_group
from check_quorum import uniforms
from check_validity import ROOT, require, sha

LOCK = "922f8df434782fd98d9d7f025f446f572ac419051266d76a5dabe72a7ea67921"
KINDS = ("even", "cluster", "burst", "half", "random")
STARTUP_LOCK = "dfb07429b8708752ed639368022789a760bdb6473a9a530107f278b5722cbdeb"
STARTUP = ("base", "front", "spread", "front_only", "spread_only")


def plan(kind, rep, i):
    if kind in STARTUP:
        _, faults = uniforms(25122552, rep, i)
        pos = np.random.default_rng([25122552, rep, i, 1]).integers(4)
        check = {t for t in range(680) if t % 4 == pos}
        if kind in ("front", "front_only"):
            check |= {t for t in range(64)}
        elif kind in ("spread", "spread_only"):
            remaining = [t for t in range(680) if t % 4 != pos]
            check |= {remaining[(k * 510) // 96] for k in range(1, 96, 2)}
        require(len(check) == (170 if kind == "base" else 218), "coverage")
        return check, faults, 0 if kind.endswith("_only") else 2
    _, faults = uniforms(25122516, rep, i)
    if kind == "random":
        random, _ = uniforms(25122517, rep, i)
        return random, faults, 16
    pos = int(np.random.default_rng([25122516, rep, i, 1]).integers(low=0, high=8))
    if kind == "cluster":
        check = set(range(pos, 680, 8)) | set(range((pos + 1) % 8, 680, 8))
    elif kind == "half":
        check = set(range(pos % 2, 680, 2))
    else:
        check = set(range(pos % 4, 680, 4))
    return check, faults, 2 if kind == "burst" else 0


def confirm(cells, baseline, models=SCHOOL[:-1]):
    checks = {v: {} for v in models}
    for key, cell in cells.items():
        track, world, name, owner = key.split("/")
        require(owner == "own", "unexpected donor")
        data = cell["schedules"]
        label = f"{track}/{world}"
        total = Counter()
        for row in data:
            total.update(row)
        loss = baseline[label]["totals"][name]["holdout"] - min(s["hold"] for s in data)
        cell.update(totals=total, worst_drop=loss)
        if name == "knn48":
            continue
        gates = checks[name]
        gates[label + "/cost"] = total["queries"] <= (142800 if track == "founders" else 20400)
        gates[label + "/hold"] = loss / 13600 <= 0.03
        if track == "founders":
            gates["first"] = data[0]["recovered"] == 80
            gates["others"] = all(s["recovered"] == 80 for s in data[1:])
        else:
            gates[label + "/matched48"] = sum(s["correct"] - s["k48_correct"] for s in data) >= 0
            peer = cells[label + "/knn48/own"]["schedules"]
            gates[label + "/own48"] = (
                sum(s["correct"] - p["correct"] for s, p in zip(data, peer, strict=True)) >= 0
            )
    require(
        len(cells) == 5 * len(models) + 4 and all(len(d) == 20 for d in checks.values()),
        "missing condition",
    )
    return dict(
        cells=cells, checks=checks, passed={k: False not in d.values() for k, d in checks.items()}
    )


def verify(har, folder, workers, study="spacing"):
    if study == "startup":
        lock, kinds, primary, model = STARTUP_LOCK, STARTUP, "front", "dual64"
    else:
        lock, kinds, primary, model = LOCK, KINDS, "burst", "fast64"
    events = folder / "events.jsonl"
    result = json.loads((folder / (study + ".json")).read_bytes())
    baseline = ROOT / "research/evidence/capacity.json"
    require(
        sha(ROOT / "research" / (study.upper() + "_PROTOCOL.md")) == lock == result["protocol"]
        and sha(baseline) == FULL == result["baseline"]
        and sha(events) == result["trace"]
        and har_eval.SHA == result["har"] == sha(har),
        "files or preregistration",
    )
    control = json.loads(baseline.read_bytes())
    for v in SCHOOL[:-1]:
        require(
            control["source"][v]
            == {k: sha(folder / v / "src" / (k + ".rs")) for k in ("control", "actor")},
            "code",
        )
    batch = list(datasets(har))
    n = 0
    direct = 0
    schemes = {}
    with events.open() as f, ProcessPoolExecutor(max_workers=workers) as pool:
        for kind in kinds:
            cells = {}
            jobs = []
            for packet in batch:
                n += verify_group(f, folder, *packet, cells, jobs, scheme=kind, sample_plan=plan)
            if kind.endswith("_only"):
                require(
                    all(s["queries"] == 20 * 218 for cell in cells.values() for s in cell["schedules"]),
                    "unequal fixed audit count",
                )
            schemes[kind] = confirm(cells, control["cells"])
            require(result["schemes"][kind] == schemes[kind], kind)
            direct += sum(pool.map(review, jobs))
            print("Verified", kind, n, direct, flush=True)
        require(not f.read() and n == result["streams"] == 11100 and direct == 1500, "coverage")
    require(
        result["schemes"] == schemes and result["passed"] == schemes[primary]["passed"][model],
        "verdict",
    )
    print("11,100 streams and 1,500 native replays verified", result["passed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--study", choices=("spacing", "startup"), default="spacing")
    args = cli.parse_args()
    verify(args.har, args.folder, args.workers, args.study)
