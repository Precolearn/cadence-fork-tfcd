"""Compare predeclared immediate and delayed controls at exactly the same two thresholds."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from impulse_limit_scores import PAIR, STATS, combine, grade, pair
from margin_grid_eval import BASE, CORNERS, MAIN, NAMES, PLAN, PRIOR, PROGRAM, ROOT, ROW, STUDY
from margin_grid_immediate import CONTROLS, FIELDS, FRESH, OLD, UNSEEN, check_corners

from tfcd.artifacts import digest, fixture

ORIGINAL = "10/110"
SPLITS = ((*OLD, *FRESH), UNSEEN)


def load_now(path):
    base = ROOT / "research/evidence/bank-count.json"
    demand(digest(base) == BASE, "immediate base")
    parent = json.loads(base.read_bytes())
    record = json.loads(path.read_bytes())
    streams = record["cells"]
    demand(
        record
        == dict(
            schema="tfcd.margin-immediate.v1",
            protocol=PLAN,
            base=BASE,
            har=parent["har"],
            fields=list(FIELDS),
            order=[*CONTROLS, *NAMES],
            cells=streams,
        ),
        "immediate settings",
    )
    demand(set(streams) == {str(n) for group in SPLITS for n in group}, "orders")
    fingerprints = set()
    for name, cell in streams.items():
        demand(len(cell["inputs"]) == 20, "founders")
        fingerprints.update(cell["inputs"])
        if int(name) not in UNSEEN:
            check_corners(cell, parent["cells"][name], parent["order"])
        for w in ("fixed", "reversing"):
            row = cell[w]
            raw = np.asarray(row["paired"])
            demand(
                raw.shape == (20, 13) and raw.dtype.kind == "i" and raw.min() >= 0 and raw.max() <= 620,
                "paired",
            )
            totals = [row["base"][k] for k in CONTROLS] + [row["arm"][k][0] for k in NAMES]
            demand(totals == raw.sum(0).tolist(), "sum")
            for k in NAMES:
                stats = row["arm"][k]
                demand(stats[0] - totals[0] == stats[5] - stats[6], "wins")
    demand(len(fingerprints) == 2080, "reuse")
    return record


def delayed(folder, prior):
    tape = json.loads((folder / "grid.json").read_bytes())
    data = folder / "grid.gz"
    _, x, y = fixture()
    target = np.roll(np.argmax(x[:, :, :2], axis=2), -10, axis=0)
    mark = hashlib.sha256()
    counts = {}
    panels = {}
    matched = {}
    saved = {}
    with gzip.open(data, "rb") as stream:
        for key in NAMES:
            for phase in range(4):
                name = f"{key}/{phase}"
                counts[name] = tape["counts"][name]
                sizes = counts[name]
                demand(len(sizes) == 20 and all(218 <= n <= 680 for n in sizes), "sizes")
                batch = []
                traces = []
                for i, n in enumerate(sizes):
                    blob = stream.read((n + 1) * ROW)
                    demand(len(blob) == (n + 1) * ROW, "truncated")
                    mark.update(blob)
                    row, trace = grade(blob, i, phase, y[i], target[i])
                    batch.append(row)
                    traces.append((*trace[:3], trace[3].copy(), trace[4]))
                panels[name] = combine(batch)
                if key in CORNERS:
                    demand(panels[name] == prior["delayed"][f"{CORNERS[key]}/{phase}"], "original corner")
                print(name, panels[name]["sustained"], panels[name]["failed"], flush=True)
                # The published anchor is the third arm in the tape. Pair each earlier arm once.
                saved[name] = traces
                anchor = f"{ORIGINAL}/{phase}"
                if anchor in saved:
                    for tag in tuple(saved):
                        if tag != anchor and tag.endswith(f"/{phase}"):
                            pairs = zip(saved[anchor], saved.pop(tag), strict=True)
                            matched[tag] = np.sum([pair(a, b) for a, b in pairs], axis=0).tolist()
        demand(not stream.read(1) and len(saved) == 4 and len(matched) == 36, "completion")
    demand(
        tape
        == dict(
            schema="tfcd.margin-tape.v1",
            protocol=PLAN,
            parent=PRIOR,
            driver=digest(PROGRAM),
            trace=mark.hexdigest(),
            archive=digest(data),
            counts=counts,
        ),
        "tape",
    )
    return panels, matched, tape


def by_start(cells, key, world, ref, seeds):
    totals = np.asarray(
        [cells[str(n)][world]["arm"][key][0] - cells[str(n)][world]["base"][ref] for n in seeds]
    )
    return [int(totals.sum()), int(totals.min()), int((totals < 0).sum())]


def gates(record, panels):
    arms = {}
    for key in NAMES:
        margins = {}
        for label in ("K48", "K96"):
            margins[label] = [
                by_start(record["cells"], key, w, label, seeds)
                for w in ("fixed", "reversing")
                for seeds in SPLITS
            ]
        phases = [panels[f"{key}/{p}"]["passed"] for p in range(4)]
        now = all(z[2] == 0 for z in margins["K48"])
        wide = all(z[2] == 0 for z in margins["K96"])
        arms[key] = dict(
            margins=margins,
            immediate=now,
            delayed=phases,
            joint=now and all(phases),
            strong=now and wide and all(phases),
        )
    passing = [k for k in NAMES if arms[k]["joint"]]
    interior = [
        k
        for k in passing
        if all(f"{int(k.split('/')[0]) + d}/{k.split('/')[1]}" in passing for d in (-2, 2))
    ]
    return dict(arms=arms, primary=MAIN in passing, passing=passing, interior=interior)


def score(folder, immediate):
    path = ROOT / "research/evidence/bank-delay.json"
    demand(digest(path) == PRIOR and digest(STUDY) == PLAN, "protocol")
    current = load_now(immediate)
    lagged, matched, tape = delayed(folder, json.loads(path.read_bytes()))
    return dict(
        schema="tfcd.margin-grid.v1",
        protocol=PLAN,
        parent=PRIOR,
        har=current["har"],
        immediate=digest(immediate),
        now=current,
        tape=tape,
        fields=list(STATS),
        pairs=[*PAIR, "clean_net"],
        order=list(NAMES),
        delayed=lagged,
        matched=matched,
        gates=gates(current, lagged),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("immediate", type=Path)
    p.add_argument("output", type=Path)
    opt = p.parse_args()
    save(opt.output, score(opt.folder, opt.immediate))
