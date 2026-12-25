"""Compare equivalent local vote differences, holding all eligibility logic fixed."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import hard_eval as hard
from capacity_build import sources
from capacity_eval import pack
from context_lock_build import ROOT, build, replace_one
from context_lock_eval import digits, run_native
from fault_eval import demand
from surprise_eval import score

from tfcd.artifacts import digest, fixture, write

PLAN = "cb96e85ad72d9c9b4f9c8d8fd9843edd25d9f9a167186b8da30ca660b3ea7fb9"
MODES = ("positive", "negative", "center")


def variant(layout, mode):
    actor, control = sources(layout)
    if mode == "center":
        return actor, replace_one(
            control,
            "        answer\n    }",
            "        let half = (answer[1] - answer[0]) * 0.5;\n        [-half, half]\n    }",
        )
    edit = {
        "positive": "answer[y] += (best - 0.7) / 0.3;",
        "negative": "answer[1 - y] -= (best - 0.7) / 0.3;",
    }[mode]
    before = (
        "            answer[e.unsigned_abs() as usize - 1] += e.signum() as f64 * (best - 0.7) / 0.3;"
    )
    after = (
        "            let y = (e.unsigned_abs() as usize - 1) ^ usize::from(e < 0);\n            " + edit
    )
    return actor, replace_one(control, before, after)


def first(u, v):
    return next((t for t, (a, b) in enumerate(zip(u, v, strict=True)) if a != b), None)


def paired(group, task):
    outcomes = {}
    for mode in ("signed", *MODES, "knn48", "knn64"):
        cells = [score(row[mode], src["truth"], src["target"], task == "founders") for row, src in group]
        hits, held, negative, positive, ts = zip(*cells, strict=True)
        metrics = dict(correct=sum(hits), hold=sum(held), by_founder=list(hits))
        if mode not in ("knn48", "knn64"):
            metrics.update(on_success=sum(positive), on_failure=sum(negative))
        if mode in MODES:
            changes = []
            altered = 0
            for row, _ in group:
                base = row["signed"]
                new = row[mode]
                changes.append([first(base[name], new[name]) for name in ("action", "context")])
                altered += sum(x != y for x, y in zip(base["local"], new["local"], strict=True))
            metrics.update(first=changes, local_changes=altered)
        if task == "founders":
            times = [n for rows in ts for n in rows]
            metrics.update(times=times, met=sum(k is not None and k <= 42 for k in times))
        outcomes[mode] = metrics
    main = outcomes["center"]
    delta = main["correct"] - outcomes["signed"]["correct"]
    if task == "founders":
        accept = main["met"] == 80 and main["correct"] * 100 >= 12400 * 98
    else:
        accept = delta >= 0 and (task == "margin" or main["correct"] >= outcomes["knn48"]["correct"])
    return dict(arms=outcomes, passed=accept and main["local_changes"] == 0, delta=delta)


def compare(har, parent, folder):
    prior = json.loads((ROOT / "research/evidence/surprise.json").read_bytes())
    demand(
        digest(ROOT / "research/VOTE_ORIGIN_PROTOCOL.md") == PLAN and digest(parent) == prior["ledger"],
        "protocol or baseline",
    )
    models, raw, truth = fixture()
    tr, a, _, te, b, _ = hard.load_har(har)
    banks = dict(real=hard.real_bank(tr, a, te, b))
    folder.mkdir(parents=True, exist_ok=False)
    result = {}
    identity = {}
    passed = {}
    path = folder / "vote-origin.jsonl.gz"
    with (
        gzip.open(parent, "rt", encoding="ascii") as prev,
        path.open("xb") as dest,
        gzip.GzipFile(filename="", fileobj=dest, mode="wb", mtime=0) as stream,
    ):
        for layout in ("native", "dual64"):
            libs = {}
            checks = {}
            for mode in MODES:
                directory = folder / (layout + "-" + mode)
                libs[mode] = build(directory, *variant(layout, mode))
                checks[mode] = {
                    name: digest(directory / "src" / (name + ".rs")) for name in ("actor", "control")
                }
                demand(checks[mode]["actor"] == prior["source"][layout]["both"]["actor"], "actor")
            identity[layout] = checks
            outcomes = {}
            for _ in range(9):
                group = []
                for i, model in enumerate(models):
                    src = json.loads(prev.readline())
                    k, task, world, index = src["id"]
                    demand(k == layout and index == i, "order")
                    if task == "third":
                        x, y, q, target = hard.founder_pack(
                            "real", i, raw, 200 + i + 25122571, banks, world == "reversing", None
                        )[:4]
                    else:
                        x, y, q, target = pack(task, world, i, banks, raw, truth)
                    stamp = hashlib.sha256(
                        x.astype("<f8").tobytes() + q.astype("<f8").tobytes()
                    ).hexdigest()
                    demand(
                        src["input"] == stamp
                        and digits(y) == src["truth"]
                        and digits(target) == src["target"],
                        "stimuli",
                    )
                    controls = {mode: run_native(model, lib, x, y, q) for mode, lib in libs.items()}
                    for arm in controls.values():
                        demand(arm["safe"] == "11" + "0" * 678, "startup")
                    stream.write(
                        (
                            json.dumps(
                                dict(id=src["id"], paths=controls), sort_keys=True, separators=(",", ":")
                            )
                            + "\n"
                        ).encode()
                    )
                    paths = src["paths"]
                    group.append(
                        (
                            dict(
                                **controls,
                                signed=paths["both"],
                                knn48=paths["knn48"],
                                knn64=paths["knn64"],
                            ),
                            src,
                        )
                    )
                key = task + "/" + world
                outcomes[key] = paired(group, task)
                print(layout, key, flush=True)
            demand(len(outcomes) == 9, "grid")
            passed[layout] = all(v["passed"] for v in outcomes.values()) and any(
                v["delta"] > 0
                for k, v in outcomes.items()
                if k.split("/")[0] in ("real", "repeat", "third")
            )
            result[layout] = outcomes
        demand(not prev.read(1), "trailing source")
    return dict(
        protocol=PLAN,
        source=identity,
        baseline=digest(parent),
        har=digest(har),
        ledger=digest(path),
        layouts=result,
        passed=passed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("har", "parent", "out"):
        parser.add_argument(arg, type=Path)
    options = parser.parse_args()
    result = compare(options.har, options.parent, options.out)
    write(options.out / "vote-origin.json", result)
    print(result["passed"])
