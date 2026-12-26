"""Replay the rotating donor design and require alignment without a fixed supplier cohort."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from balanced_origin_scores import FIELDS, play
from cohort_alarm_scores import population
from fault_eval import demand, save
from issued_history_scores import library
from live_context_eval import ROOT
from rotating_source_draw import BASE, panel, sample, seating

from tfcd.artifacts import digest, fixture

PLAN = "f2b1c1537dcd4392982dccad46a6986ba49530074848bec64a82754ad47988f8"
PARENT = "4d05d343055d1c074a91c91a7bfedb067e77eb8b0e010d578bd7e7980b4d42ce"
DRAW = "889529c397655343334fe5cc5da85c2c5e0037ffaaaf9245c9c2ff8c1aba4ad8"
CONTRASTS = ("over_R", "over_G", "over_Z", "over_U", "extra_alignment")


def contrasts(rows):
    def gain(src, arm):
        return sum(row["arms"][src + "/" + arm][0] for row in rows)

    out = {}
    u = gain("U", "RP")
    own = u - gain("U", "G")
    for name in "DE":
        score = gain(name, "RP")
        aligned = score - gain(name, "G")
        out[name] = [score, aligned, score - gain(name, "Z"), score - u, aligned - own]
    return out


def aggregate(people, roles, table):
    points = []
    omitted = {str(p): [] for p in people}
    for row, totals in zip(roles, table, strict=True):
        for j, key in enumerate("DE", 1):
            diff = totals[key]
            points.append(diff)
            for p in set(people) - set(row[0] + row[j]):
                omitted[str(p)].append(diff)
    demand(len(points) == 60 and all(len(v) == 24 for v in omitted.values()), "omissions")
    all_rows = np.asarray(points)
    batches = all_rows.reshape(3, 20, 5).sum(1)
    net = all_rows.sum(0)
    reduced = {k: np.asarray(v).sum(0).tolist() for k, v in omitted.items()}
    demand(np.array_equal(12 * net, np.sum(list(reduced.values()), axis=0)), "overlap")
    gap = all_rows[::2].sum(0) - all_rows[1::2].sum(0)
    return dict(
        total=net.tolist(),
        gap=gap.tolist(),
        batches=batches.tolist(),
        excluded=reduced,
        passed=bool(batches.min() > 0 and np.min(list(reduced.values())) > 0),
    )


def score(har):
    parent = ROOT / "research/evidence/balanced-origin.json"
    demand(digest(parent) == PARENT and digest(har) == json.loads(parent.read_bytes())["har"], "parent")
    demand(
        digest(ROOT / "research/ROTATING_SOURCE_PROTOCOL.md") == PLAN
        and digest(ROOT / "tools/rotating_source_draw.py") == DRAW,
        "plan",
    )
    models, _, _ = fixture()
    train, test = population(har)
    people = seating(train[2], test[2])
    data = [np.concatenate(z) for z in zip(train, test, strict=True)]
    roles, edges, mix = panel(people)
    cells = {}
    summary = {}
    with TemporaryDirectory() as tmp:
        lib = library(Path(tmp))
        for world in ("fixed", "all"):
            table = []
            for fold, allocation in enumerate(roles):
                rows = []
                for k in range(9):
                    n = 9 * fold + k
                    draw = sample(data, allocation, fold, k)
                    rows.append(play(lib, models[n % 20], (data, data), draw, BASE + n, world))
                row = contrasts(rows)
                table.append(row)
                cells[f"{world}/{fold}"] = dict(contrasts=row, rows=rows)
                print(world, fold, flush=True)
            summary[world] = aggregate(people, roles, table)
    return dict(
        schema="tfcd.rotating-source.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        sampler=DRAW,
        fields=list(FIELDS),
        definitions=list(CONTRASTS),
        seats=people,
        assignments=roles,
        coverage=edges,
        mix=mix,
        cells=cells,
        summary=summary,
        passed=all(r["passed"] for r in summary.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.har))
