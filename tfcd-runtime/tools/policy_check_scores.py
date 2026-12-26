"""Evaluate eight locked splits against matched baselines and all actual fault sites."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from margin_grid_immediate import CONTROLS, FIELDS
from negative_split_scores import midpoint
from policy_check_eval import BASE, CASES, KEYS, ORDERS, PARENT, PLAN, TRIALS, scope
from write_reasons_eval import ROW
from write_reasons_scores import WORLDS, delayed, margins

from tfcd.artifacts import digest

SPLIT = BASE.parent / "negative-split.json"
ORIGIN = "9c1135b2be98ccee674c52fa0e23b3f905392dbae44303381789fbe557e99eed"


def locks():
    scope(1)
    demand(digest(SPLIT) == ORIGIN, "sweep evidence")
    rows = json.loads(SPLIT.read_bytes())["panels"]
    result = {}
    for num, rule in [(5, 250), (7, 254)]:
        for kind, axis in [
            ("local", "local_against"),
            ("vote", "vote_low"),
            ("fast", "fast_high"),
            ("gap", "gap_low"),
        ]:
            key = f"{kind}{num}"
            item = rows[f"{rule}/{axis}"]
            cut = None if kind == "local" else midpoint(item["passed"])
            demand(cut == CASES[key] == item["midpoint"], "frozen cut")
            result[key] = item
        for reject in ("vote_high", "fast_low", "gap_high"):
            demand(not rows[f"{rule}/{reject}"]["passed"], "all axes")
    return result


def history(path, old, frozen):
    r = json.loads(path.read_bytes())
    cells = r["cells"]
    demand(
        r
        == dict(
            schema="tfcd.policy-now.v1",
            **scope(1),
            har=r["har"],
            fields=list(FIELDS),
            order=[*CONTROLS, *KEYS],
            cells=cells,
        ),
        "metadata",
    )
    demand(
        old["starts"] == list(ORDERS)
        and set(cells) == set(map(str, ORDERS))
        and len({value for u in cells.values() for value in u["inputs"]}) == 4000,
        "panel",
    )
    now = {}
    for w, world in enumerate(WORLDS):
        rows = []
        for i, seed in enumerate(ORDERS):
            rec = cells[str(seed)][world]
            table = np.asarray(rec["paired"])
            demand(table.shape == (20, 11) and 0 <= table.min() <= table.max() <= 620, "paired sample")
            total = table.sum(0).tolist()
            demand(total[:3] == old["now"][world][i][:3], "controls")
            for j, key in enumerate(KEYS, 3):
                demand(total[j] == rec["arm"][key][0], "total")
                if seed == 2027072101:
                    demand(total[j] - total[0] == frozen[key]["at_choice"][w], "seed anchor")
            rows.append(total)
        now[world] = rows
    return now


def records(folder, book):
    archive = folder / "paths.gz"
    counts = book["counts"]
    demand(
        book
        == dict(
            schema="tfcd.policy-late.v1",
            protocol=PLAN,
            parent=PARENT,
            settings=CASES,
            counts=counts,
            trace=book["trace"],
            archive=digest(archive),
        )
        and set(counts) == set(KEYS),
        "tape",
    )
    trace = hashlib.sha256()
    with gzip.open(archive, "rb") as stream:
        for key in KEYS:
            for job, n in zip(TRIALS, counts[key], strict=True):
                demand(isinstance(n, int) and 218 <= n <= 680, "length")
                blob = stream.read((n + 1) * ROW)
                demand(len(blob) == (n + 1) * ROW, "shortened")
                trace.update(blob)
                yield key, job, blob
        demand(not stream.read(1) and trace.hexdigest() == book["trace"], "stream digest")


def compare_shifted(states, key, panel):
    demand(len(states) == 2, "both known paths")
    cut = 0.0 if CASES[key] is None else CASES[key]
    for paths, state in zip(panel["retained"], states, strict=True):
        prior = [row[-1] for row in paths if row[0] <= cut < row[1]]
        actual = np.packbits(state, bitorder="little").tobytes()
        demand([hashlib.sha256(actual).hexdigest()] == prior, "shifted anchor")


def grade(key, now, rows, old):
    idx = 3 + KEYS.index(key)
    worlds = {}
    for world in WORLDS:
        col = np.array(now[world])[:, idx]
        before = np.array(old["now"][world])
        worlds[world] = {
            name: margins(col - before[:, old["order"].index(name)]) for name in (*CONTROLS, "m7", "n5")
        }
    live = all(r["K48"][1] >= 0 for r in worlds.values())
    counts = np.asarray([r["stages"] for r in rows])
    ok = counts[:, 3] == 0
    changes = {}
    for base in ("m7", "n5"):
        clean = [r["normal"][4] - f["normal"][4] for r, f in zip(rows, old["late"][base], strict=True)]
        changes[base] = [sum(clean), min(clean), sum(d < 0 for d in clean)]
    primary = changes["m7"]
    return dict(
        margins=worlds,
        immediate=live,
        clean_min=primary[1],
        clean_lower=primary[2],
        families=int((~ok).sum()),
        stages=counts.sum(0).tolist(),
        paths=sum(r["paths"] for r in rows),
        joint=live and bool(ok.all()) and primary[1] >= 0,
        normal=changes,
    )


def score(folder, path):
    frozen = locks()
    old = json.loads(BASE.read_bytes())
    now = history(path, old, frozen)
    late = {k: [] for k in KEYS}
    hits = {}
    meta = json.loads((folder / "masks.json").read_bytes())
    for key, job, raw in records(folder, meta):
        row, target, states = delayed(job, raw, None, None, False)
        late[key].append(row)
        if job[-1]:
            compare_shifted(states, key, frozen[key])
            hits[key] = target
    arms = {k: grade(k, now, late[k], old) for k in KEYS}
    return dict(
        schema="tfcd.policy-check.v1",
        protocol=PLAN,
        parent=PARENT,
        split=ORIGIN,
        tape=meta,
        immediate=digest(path),
        order=[*CONTROLS, *KEYS],
        starts=list(ORDERS),
        now=now,
        late=late,
        graded=dict(arms=arms, passing=[k for k in KEYS if arms[k]["joint"]], primary="local5"),
        held621=hits,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("immediate", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder, args.immediate))
