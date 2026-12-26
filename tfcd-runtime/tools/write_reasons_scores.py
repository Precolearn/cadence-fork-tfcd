"""Compare all fifteen insertion rules against the frozen trajectory and two local controls."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from impulse_limit_scores import decode
from single_fault_scores import SWITCHES
from switch_confirm_eval import CHOICE, family
from switch_outage_eval import BAD, CONFIRM, CUTS, ITEM, PREVIOUS, RANGE, shifted
from switch_outage_eval import PARENT as CONFIRMED
from switch_range_scores import LINK, ROLES, WORLDS, pick
from write_reasons_eval import BASE, CHANGES, CONTROLS, DESIGN, FIELDS, ORDERS, PARENT, PLAN, ROW, TRIALS
from write_reasons_trace import trace_pair

from tfcd.artifacts import digest, fixture


def anchors():
    demand(
        digest(BASE) == PARENT
        and digest(DESIGN) == PLAN
        and digest(CONFIRM) == CONFIRMED
        and digest(RANGE) == PREVIOUS
        and digest(ROLES) == LINK,
        "ancestry",
    )
    return tuple(json.loads(f.read_bytes()) for f in (ROLES, RANGE, CONFIRM))


def margins(delta):
    return [
        int(delta.sum()),
        int(delta.min()),
        int(np.count_nonzero(delta < 0)),
        ORDERS[int(delta.argmin())],
    ]


def history(path, prior, selected, confirmed):
    r = json.loads(path.read_bytes())
    cells = r["cells"]
    demand(
        r
        == dict(
            schema="tfcd.reasons-now.v1",
            protocol=PLAN,
            parent=PARENT,
            har=prior["har"],
            fields=list(FIELDS),
            order=[*CONTROLS, *CHANGES],
            cells=cells,
        ),
        "immediate",
    )
    demand(
        set(cells) == set(map(str, ORDERS))
        and len({v for t in cells.values() for v in t["inputs"]}) == 4000,
        "starts",
    )
    paired = {}
    for w in WORLDS:
        scores = []
        for seed in map(str, ORDERS):
            old = seed in selected["now"]
            origin = (prior["now"] if old else confirmed)["cells"][seed]
            rec = cells[seed][w]
            vals = np.asarray(rec["paired"])
            demand(
                vals.shape == (20, 18)
                and 0 <= vals.min() <= vals.max() <= 620
                and cells[seed]["inputs"] == origin["inputs"],
                "pairing",
            )
            demand(
                vals[:, : 3 if old else 4].tolist()
                == [v[: 3 if old else 4] for v in origin[w]["paired"]],
                "control",
            )
            totals = vals.sum(0)
            demand([rec["arm"][k][0] for k in CHANGES] == totals[3:].tolist(), "score")
            if old:
                demand(
                    (totals[3] - totals[:2]).tolist() == selected["now"][seed][w][-2:], "prior selected"
                )
            else:
                demand(rec["arm"]["m7"] == origin[w]["arm"]["fixed-switch"], "new midpoint")
            scores.append(totals.tolist())
        paired[w] = scores
    return paired


def records(folder, book):
    archive = folder / "paths.gz"
    counts = book["counts"]
    demand(
        book
        == dict(
            schema="tfcd.reasons-late.v1",
            protocol=PLAN,
            parent=PARENT,
            counts=counts,
            trace=book["trace"],
            archive=digest(archive),
        )
        and set(counts) == set(CHANGES),
        "tape",
    )
    trace = hashlib.sha256()
    with gzip.open(archive, "rb") as stream:
        for key in CHANGES:
            for job, n in zip(TRIALS, counts[key], strict=True):
                demand(isinstance(n, int) and 218 <= n <= 680, "length")
                blob = stream.read((n + 1) * ROW)
                demand(len(blob) == (n + 1) * ROW, "shortened")
                trace.update(blob)
                yield key, job, blob
        demand(not stream.read(1) and trace.hexdigest() == book["trace"], "stream digest")


def delayed(job, raw, selected, confirmed, baseline):
    p, i, move = job
    _, x, y = shifted() if move else fixture()
    target = x[(i + 10) % 20, :, :2].argmax(1)
    row = family(raw, CUTS if move else SWITCHES, p, i, y[i], target)
    chosen = None
    witnesses = []
    if move:
        states, _ = decode(raw)
        if states[0, 1, BAD]:
            k = int(states[0, 1, :BAD].sum()) + 1
            witnesses = [states[0], states[k]]
            chosen = [int(s[2, ITEM] == target[ITEM]) for s in witnesses]
        if baseline:
            demand(row == confirmed["runs"][-1] and len(witnesses) == 2, "shifted control")
    elif baseline:
        original = selected["late"][20 * p + i]
        known = pick(original["clean"], CHOICE)
        demand(
            row["normal"][1:5] == known[3:7]
            and row["normal"][5:] == known[10:]
            and row["paths"] == pick(original["sites"], CHOICE)[2] + 1
            and not row["failed"],
            "old clean",
        )
    return row, chosen, witnesses


def grade(paired, late):
    grades = {}
    passing = []
    for idx, name in enumerate(CHANGES, 3):
        worlds = {}
        for w in WORLDS:
            data = np.asarray(paired[w])
            worlds[w] = {
                k: margins(data[:, idx] - data[:, j]) for j, k in enumerate(["K48", "K96", "H", "m7"])
            }
        rows = late[name]
        marks = np.array([r["stages"] for r in rows])
        clean = [r["normal"][4] - b["normal"][4] for r, b in zip(rows, late["m7"], strict=True)]
        live = all(v["K48"][2] == 0 for v in worlds.values())
        ok = live and not marks.any() and min(clean) >= 0
        if ok:
            passing.append(name)
        grades[name] = dict(
            margins=worlds,
            immediate=live,
            clean_min=min(clean),
            clean_lower=sum(v < 0 for v in clean),
            families=int(np.count_nonzero(marks[:, 3])),
            stages=marks.sum(0).tolist(),
            paths=sum(v["paths"] for v in rows),
            joint=ok,
        )
    return dict(arms=grades, passing=passing, primary="n4")


def score(folder, path):
    prior, selected, confirmed = anchors()
    paired = history(path, prior, selected, confirmed)
    meta = json.loads((folder / "masks.json").read_bytes())
    late = {k: [] for k in CHANGES}
    targets = {}
    for key, job, blob in records(folder, meta):
        row, hit, witnesses = delayed(job, blob, selected, confirmed, key == "m7")
        late[key].append(row)
        if job[-1]:
            targets[key] = hit
            if key == "m7":
                trace = trace_pair(witnesses)
    return dict(
        schema="tfcd.write-reasons.v1",
        protocol=PLAN,
        parent=PARENT,
        tape=meta,
        immediate=digest(path),
        order=[*CONTROLS, *CHANGES],
        starts=list(ORDERS),
        now=paired,
        late=late,
        graded=grade(paired, late),
        held621=targets,
        probe=trace,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("immediate", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder, args.immediate))
