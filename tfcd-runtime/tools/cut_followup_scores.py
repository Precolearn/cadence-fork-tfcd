"""Score preselected representatives. Run the shifted challenge only after clearing both gates."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from cut_followup_eval import BASE, BATCHES, HELD, ORDERS, PARENT, PLAN, scope
from cut_shift_cache import scan
from fault_eval import demand, save
from margin_grid_eval import ROW
from margin_grid_immediate import CONTROLS, FIELDS
from write_reasons_eval import TRIALS
from write_reasons_scores import WORLDS, delayed

from tfcd.artifacts import digest

OLD = BASE.with_name("write-reasons.json")
SPLIT = BASE.with_name("negative-split.json")


def summarize(v, seeds):
    return [int(v.sum()), int(v.min()), int((v < 0).sum()), int(seeds[int(v.argmin())])]


def immediate(path, keys, old):
    data = json.loads(path.read_bytes())
    cells = data["cells"]
    demand(
        data
        == dict(
            schema="tfcd.followup-now.v1",
            **scope(1),
            har=data["har"],
            fields=list(FIELDS),
            order=[*CONTROLS, *keys],
            cells=cells,
        ),
        "metadata",
    )
    demand(
        set(cells) == set(map(str, BATCHES))
        and len({u for d in cells.values() for u in d["inputs"]}) == 5280,
        "draws",
    )
    demand(
        old["starts"] == list(ORDERS) and data["har"] == json.loads(SPLIT.read_bytes())["meta"]["har"],
        "origins",
    )
    panels = {}
    for world in WORLDS:
        totals = []
        for j, seed in enumerate(BATCHES):
            entry = cells[str(seed)][world]
            table = np.asarray(entry["paired"])
            demand(
                table.shape == (20, len(keys) + 3) and 0 <= table.min() <= table.max() <= 620, "paired"
            )
            pooled = table.sum(0).tolist()
            demand(pooled[:3] == [entry["base"][k] for k in CONTROLS], "control")
            if j < len(ORDERS):
                demand(pooled[:3] == old["now"][world][j][:3], "control repeat")
            demand(pooled[3:] == [entry["arm"][key][0] for key in keys], "arm totals")
            totals.append(pooled[:3] + [n for key in keys for n in entry["arm"][key][:3]])
        panels[world] = totals
    return panels


def grade(now, idx, rows, baseline):
    groups = {}
    for label, start, seeds in [("history", 0, ORDERS), ("held", len(ORDERS), HELD)]:
        stats = {}
        for world in WORLDS:
            mat = np.asarray(now[world][start : start + len(seeds)])
            col = 3 + idx * 3
            stats[world] = {
                name: summarize(mat[:, col] - mat[:, k], seeds) for k, name in enumerate(CONTROLS)
            }
            stats[world]["work"] = mat[:, col : col + 3].sum(0).tolist()
        groups[label] = stats
    ok = all(entry["K48"][1] >= 0 for group in groups.values() for entry in group.values())
    normal = [r["normal"][4] - base["normal"][4] for r, base in zip(rows, baseline, strict=True)]
    stages = np.asarray([row["stages"] for row in rows])
    n = int((stages[:, 3] > 0).sum())
    return dict(
        comparisons=groups,
        clean_min=min(normal),
        lower=sum(g < 0 for g in normal),
        failed=n,
        stages=stages.sum(0).tolist(),
        paths=sum(r["paths"] for r in rows),
        eligible=ok and min(normal) >= 0 and n == 0,
    )


def screen(folder, im):
    frozen = scope(1)
    keys = list(frozen["points"])
    old = json.loads(OLD.read_bytes())
    demand(digest(OLD) == "bbef84e5e40e29bd33e415f073b7bdeddc34a11d871ab7e217b18857213e2735", "old")
    now = immediate(im, keys, old)
    tape = json.loads((folder / "masks.json").read_bytes())
    archive = folder / "paths.gz"
    counts = tape["counts"]
    demand(
        tape
        == dict(
            schema="tfcd.followup-late.v1",
            **frozen,
            counts=counts,
            trace=tape["trace"],
            archive=digest(archive),
        )
        and set(counts) == set(keys),
        "tape",
    )
    chain = hashlib.sha256()
    rows = {}
    grades = {}
    with gzip.open(archive, "rb") as stream:
        for idx, key in enumerate(keys):
            rows[key] = []
            for job, n in zip(TRIALS, counts[key], strict=True):
                demand(218 <= n <= 680, "count")
                blob = stream.read((1 + n) * ROW)
                demand(len(blob) == (1 + n) * ROW, "truncation")
                chain.update(blob)
                row, _, _ = delayed(job, blob, None, None, False)
                rows[key].append(row)
            grades[key] = grade(now, idx, rows[key], old["late"]["m7"])
        demand(not stream.read(1) and chain.hexdigest() == tape["trace"], "stream")
    return dict(
        schema="tfcd.cut-followup.v1",
        protocol=PLAN,
        parent=PARENT,
        tape=tape,
        immediate=digest(im),
        starts=list(BATCHES),
        order=[*CONTROLS, *keys],
        fields=["correct", "changes", "writes"],
        now=now,
        late=rows,
        graded=grades,
    )


def result(folder, details, generate, workers=2):
    follow = {}
    if generate:
        folder.mkdir()
    for key, g in details["graded"].items():
        path = folder / (key + ".gz")
        if g["eligible"]:
            follow[key] = scan(path, key, details["tape"]["points"], workers, generate)
        else:
            demand(not path.exists(), "ineligible")
    return dict(**details, challenge=follow)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("immediate", type=Path)
    p.add_argument("shifted", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--generate", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    evidence = screen(a.folder, a.immediate)
    print({k: g["eligible"] for k, g in evidence["graded"].items()}, flush=True)
    save(a.output, result(a.shifted, evidence, a.generate, a.workers))
