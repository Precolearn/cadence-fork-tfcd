"""Report every conditional edge and all interactions, keeping full and intersected trials distinct."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from conflict_roles_eval import (
    CONTROLS,
    CORNERS,
    CUBE,
    DESIGN,
    FIELDS,
    GRID,
    HELD,
    KNOWN,
    MAIN,
    PARENT,
    PLAN,
    PROGRAM,
    revisit,
)
from fault_eval import demand, save
from impulse_limit_scores import STATS, combine, grade
from margin_grid_eval import ROW

from tfcd.artifacts import digest, fixture

FIXED = "214637ea08fe2d4f3d586527188ce13f21cdb9a727c4c41bc0856d2db72625d6"
AXES = "WIS"
COLUMNS = [
    "common",
    "improved",
    "regressed",
    "lost_sites",
    "lost_failed",
    "added_sites",
    "added_failed",
    "delta_correct",
    "delta_hold",
]
COMMON = [
    "passed_families",
    "clean_correct",
    "clean_held",
    "shared_sites",
    "shared_failed",
    "shared_correct",
    "shared_held",
    "other_sites",
    "other_failed",
]


def edges():
    for pos in range(3):
        for key in CUBE:
            if key[pos] == "L":
                yield key, key[:pos] + "H" + key[pos + 1 :]


def factorial(rows):
    demand(set(rows) == set(CUBE), "incomplete cube")
    table = np.asarray([rows[k] for k in CUBE], dtype=np.int64)
    signs = np.array([[1 if letter == "H" else -1 for letter in word] for word in CUBE])
    terms = {}
    for subset in range(1, 8):
        cols = [i for i in range(3) if subset & (1 << i)]
        weights = signs[:, cols].prod(1)
        terms["".join(AXES[i] for i in cols)] = (weights @ table).tolist()
    diffs = {a + "-" + b: (table[CUBE.index(b)] - table[CUBE.index(a)]).tolist() for a, b in edges()}
    return dict(values=rows, effects=terms, edges=diffs)


def immediate(path, prior):
    demand(digest(path) == FIXED, "immediate identity")
    record = json.loads(path.read_bytes())
    cells = record["cells"]
    demand(
        record
        == dict(
            schema="tfcd.roles-immediate.v1",
            protocol=PLAN,
            parent=PARENT,
            har=prior["har"],
            fields=list(FIELDS),
            order=[*CONTROLS, *CUBE],
            cells=cells,
        ),
        "settings",
    )
    demand(set(cells) == set(map(str, (*KNOWN, *HELD))), "starts")
    for seed in KNOWN:
        revisit(cells[str(seed)], prior["cells"][str(seed)], prior["order"])
    demand(len({h for v in cells.values() for h in v["inputs"]}) == 2720, "duplicate")
    stats = {k: {} for k in CUBE}
    effects = {}
    for world in ["fixed", "reversing"]:
        for batch, seeds in [("known", KNOWN), ("new", HELD)]:
            label = world + "/" + batch
            rows = [cells[str(seed)][world] for seed in seeds]
            scores = np.asarray([r["paired"] for r in rows])
            demand(
                scores.shape == (len(rows), 20, 11) and scores.min() >= 0 and scores.max() <= 620,
                "scores",
            )
            totals = scores.sum(1)
            counts = {}
            for i, k in enumerate(CUBE):
                v = np.asarray([r["arm"][k] for r in rows])
                demand(
                    np.array_equal(v[:, 0], totals[:, i + 3])
                    and np.array_equal(v[:, 0] - totals[:, 0], v[:, 5] - v[:, 6]),
                    "baseline",
                )
                counts[k] = v[:, :3].sum(0).tolist()
                entry = {}
                for j, base in enumerate(("K48", "K96")):
                    delta = totals[:, i + 3] - totals[:, j]
                    entry[base] = [
                        int(delta.sum()),
                        int(delta.min()),
                        int((delta < 0).sum()),
                        seeds[int(delta.argmin())],
                    ]
                stats[k][label] = entry
            effects[label] = factorial(counts)
    return record, stats, effects


def compare(a, b):
    # First column is a queried site's score or -1 for an unasked position.
    left, right = a[..., 0] >= 0, b[..., 0] >= 0
    old, new = a[..., 1] == 1, b[..., 1] == 1
    together = left & right
    removed = left & ~right
    added = right & ~left
    row = [
        int(z.sum())
        for z in (
            together,
            together & old & ~new,
            together & ~old & new,
            removed,
            removed & old,
            added,
            added & new,
        )
    ]
    demand(int(new.sum() - old.sum()) == row[2] - row[1] - row[4] + row[6], "failure accounting")
    return row + [int((b[..., j] - a[..., j])[together].sum()) for j in (0, 2)]


def matching(matrices, panels):
    common = np.logical_and.reduce([v[:, :, 0] >= 0 for v in matrices.values()])
    rows = {}
    for k, g in matrices.items():
        f = panels[k]["rows"]
        queried = g[:, :, 0] >= 0
        rest = queried & ~common
        failed = g[:, :, 1] == 1
        row = [
            sum(b["failed"] == 0 for b in f),
            panels[k]["clean"][1],
            panels[k]["clean"][4],
            int(common.sum()),
            int((common & failed).sum()),
            int(g[:, :, 0][common].sum()),
            int(g[:, :, 2][common].sum()),
            int(rest.sum()),
            int((rest & failed).sum()),
        ]
        demand(row[3] + row[7] == panels[k]["fault"][0], "denominator")
        rows[k] = row
    paired = {a + "-" + b: compare(matrices[a], matrices[b]) for a, b in edges()}
    return dict(counts=rows, equal=factorial({k: r[:7] for k, r in rows.items()}), paired=paired)


def delayed(folder, prior):
    tape = json.loads((folder / "roles.json").read_bytes())
    archive = folder / "grid.gz"
    _, x, y = fixture()
    targets = np.roll(np.argmax(x[:, :, :2], axis=2), -10, axis=0)
    trace = hashlib.sha256()
    sizes = {}
    panels = {}
    keep = {}
    with gzip.open(archive, "rb") as stream:
        for k in CUBE:
            for p in range(4):
                name = f"{k}/{p}"
                n = tape["counts"][name]
                demand(len(n) == 20 and all(218 <= v <= 680 for v in n), "queries")
                sizes[name] = n
                matrix = np.full((20, 680, 3), -1, dtype=np.int16)
                batch = []
                for i, length in enumerate(n):
                    chunk = stream.read((length + 1) * ROW)
                    demand(len(chunk) == (length + 1) * ROW, "history")
                    trace.update(chunk)
                    row, (sites, good, correct, _, held) = grade(chunk, i, p, y[i], targets[i])
                    demand(len(sites) == length + 1 and sites[0] == -1, "coverage")
                    matrix[i, sites[1:]] = np.column_stack([correct[1:], ~good[1:], held[1:]])
                    batch.append(row)
                keep[name] = matrix
                panels[name] = combine(batch)
                if k in CORNERS:
                    demand(panels[name] == prior[f"{CORNERS[k]}/{p}"], "known paths")
                print(name, panels[name]["failed"], flush=True)
        demand(not stream.read(1), "unused")
    demand(
        tape
        == dict(
            schema="tfcd.roles-tape.v1",
            protocol=PLAN,
            parent=PARENT,
            driver=digest(PROGRAM),
            counts=sizes,
            trace=trace.hexdigest(),
            archive=digest(archive),
        ),
        "archive",
    )
    effects = []
    for p in range(4):
        effects.append(
            matching({k: keep[f"{k}/{p}"] for k in CUBE}, {k: panels[f"{k}/{p}"] for k in CUBE})
        )
    return tape, panels, effects


def gates(margins, panels):
    results = {}
    for k in CUBE:
        immediate = all(row["K48"][1] >= 0 for row in margins[k].values())
        harder = all(row["K96"][1] >= 0 for row in margins[k].values())
        phases = [panels[f"{k}/{p}"]["passed"] for p in range(4)]
        joint = immediate and all(phases)
        results[k] = dict(immediate=immediate, delayed=phases, joint=joint, strong=joint and harder)
    return dict(
        arms=results, primary=results[MAIN]["joint"], passing=[k for k in CUBE if results[k]["joint"]]
    )


def score(folder, path):
    demand(digest(DESIGN) == PLAN and digest(GRID) == PARENT, "origin")
    prior = json.loads(GRID.read_bytes())
    now, margins, fast = immediate(path, prior["now"])
    tape, panels, slow = delayed(folder, prior["delayed"])
    return dict(
        schema="tfcd.conflict-roles.v1",
        protocol=PLAN,
        parent=PARENT,
        order=list(CUBE),
        har=now["har"],
        immediate=FIXED,
        now=now,
        margins=margins,
        now_effects=fast,
        tape=tape,
        fields=list(STATS),
        comparisons=COLUMNS,
        intersection=COMMON,
        delayed=panels,
        late_effects=slow,
        gates=gates(margins, panels),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("immediate", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder, args.immediate))
