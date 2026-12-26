"""Measure frozen-table performance separately from retrospective enumeration."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from disagreement_route_eval import CODE, WIDTH
from disagreement_route_scores import WORLDS
from fault_eval import demand, save
from support_table_eval import LOCK, SIDES, STARTS
from support_table_select import PLAN, PRIOR, baseline, build, old, play, totals

from tfcd.artifacts import digest

DETAILS = (
    "net_K",
    "min_K",
    "first_K",
    "negative_K",
    "changed",
    "idle",
    "exhausted",
    "low",
    "net_H",
    "min_H",
    "first_H",
    "negative_H",
)
REPORT = (0, 136, 143, 175, 204, 207, 255)


def challenge(exe, folder):
    meta = json.loads((folder / "groups.json").read_bytes())
    f = folder / "proposals.gz"
    demand(
        meta
        == dict(
            schema="tfcd.support-table-inputs.v1",
            protocol=PLAN,
            choice=LOCK,
            har=json.loads(PRIOR.read_bytes())["tape"]["har"],
            driver=CODE,
            starts=list(STARTS),
            orders=meta["orders"],
            trace=meta["trace"],
            archive=digest(f),
        ),
        "tape",
    )
    stamp = hashlib.sha256()
    with gzip.open(f, "rb") as g:
        for i, key in enumerate(SIDES):
            raw = g.read(256 * WIDTH)
            demand(len(raw) == 256 * WIDTH, "length")
            stamp.update(raw)
            yield key, STARTS[256 * i : 256 * (i + 1)], play(exe, raw), baseline(raw)
        demand(not g.read(1) and stamp.hexdigest() == meta["trace"], "sealed")


def summary(starts, rows, ref, idx):
    g, c = rows[..., 0], rows[..., 1]
    a = g.sum(1)
    moves = c.sum(1)
    b = a - ref[:, None]
    low = np.minimum(0, g.min((0, 1)))
    x = np.asarray(starts)
    losses = (g < 0).sum((0, 1))
    series = np.stack(
        [
            a.sum(0),
            a.min(0),
            x[a.argmin(0)],
            (a < 0).sum(0),
            moves.sum(0),
            (moves == 0).sum(0),
            losses,
            low,
            b.sum(0),
            b.min(0),
            x[b.argmin(0)],
            (b < 0).sum(0),
        ],
        axis=1,
    )
    good = (series[:, 0] > 0) & (series[:, 1] >= 0) & (series[:, 5] == 0) & (series[:, 7] >= -1)
    failures = np.flatnonzero((a[:, idx] < 0) | (moves[:, idx] == 0))
    detail = None
    if len(failures):
        i = int(failures[0])
        detail = dict(start=starts[i], paths=rows[i, :, idx].tolist())
    chosen = np.stack([x, a[:, idx], b[:, idx], moves[:, idx], (g[:, :, idx] < 0).sum(1)], axis=1)
    return dict(
        totals={str(k): series[k].tolist() for k in sorted({idx, *REPORT})},
        groups=chosen.tolist(),
        first=detail,
        passed=bool(good[idx]),
        no_worse_H=bool(b[:, idx].min() >= 0),
        all_totals=hashlib.sha256(series.astype("<i8").tobytes()).hexdigest(),
    ), good


def evaluate(stream, idx):
    stamp = hashlib.sha256()
    passing = np.ones(256, bool)
    panels = {}
    for key, starts, matrix, ref in stream:
        stamp.update(matrix.astype("<i2", copy=False).tobytes())
        table = {}
        for w, label in enumerate(WORLDS):
            result, good = summary(starts, matrix[:, :, w], ref[:, w], idx)
            table[label] = result
            passing &= good
            print(key, label, result["totals"][str(idx)], flush=True)
        panels[key] = table
    return dict(paths=stamp.hexdigest(), passing=np.flatnonzero(passing).tolist(), panels=panels)


def score(previous, extra, choice, folder):
    demand(digest(choice) == LOCK, "selection")
    frozen = json.loads(choice.read_bytes())
    idx = frozen["candidate"]
    with TemporaryDirectory() as tmp:
        exe = build(tmp)
        demand(frozen == totals(old(exe, previous, extra)), "previous only")
        prior = evaluate(old(exe, previous, extra), idx)
        demand(prior["paths"] == frozen["trace"], "selection order")
        new = evaluate(challenge(exe, folder), idx)
    joint = sorted(set(prior["passing"]) & set(new["passing"]))
    return dict(
        schema="tfcd.support-table.v1",
        protocol=PLAN,
        choice=frozen,
        seal=LOCK,
        fields=list(DETAILS),
        group=["start", "net_K", "net_H", "changes", "exhausted"],
        tape=json.loads((folder / "groups.json").read_bytes()),
        prior=prior,
        new=new,
        all_pass=joint,
        passed=idx in new["passing"],
        also_H=all(r["no_worse_H"] for panel in new["panels"].values() for r in panel.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("previous", "extra", "choice", "folder", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    save(a.output, score(a.previous, a.extra, a.choice, a.folder))
