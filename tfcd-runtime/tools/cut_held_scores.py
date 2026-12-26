"""Calculate the worst paired margin and its first witness over complete held bands."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from check_context_lock import votes
from cut_elimination_eval import CODE, WORLDS, cuts, draws, read_trial
from cut_held_eval import HELD, PARENT, PLAN, scope
from fault_eval import demand, save
from live_context_eval import train_data

from tfcd.artifacts import digest


def join(edges, mask):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [[edges[i], edges[j]] for i, j in changes.reshape(-1, 2)]


def analyze(label, lo, hi, columns, seeds):
    demand(len(columns) == len(seeds) and 2027085501 in seeds, "batches")
    x = np.unique(np.concatenate([q[0] for _, streams in columns for q in streams]))
    demand(x[0] == lo and x[-1] < hi, "span")
    table = []
    for base, streams in columns:
        pairs = np.stack(
            [score[np.searchsorted(axis, x, side="right") - 1] for axis, score in streams]
        ).reshape(20, 2, -1)
        table.append(pairs.sum(0) - np.asarray(base)[:, None])
    values = np.vstack(table)
    worst = values.min(0)
    idx = values.argmin(0)
    rejected = (values < 0).sum(0)
    ends = [*x.tolist(), hi]
    focus = seeds.index(2027085501) * 2
    records = [
        [a, b, int(d), seeds[k // 2], WORLDS[k % 2], int(n)]
        for a, b, d, k, n in zip(ends[:-1], ends[1:], worst, idx, rejected, strict=True)
    ]
    return dict(
        name=label,
        span=[lo, hi],
        records=records,
        survive=join(ends, worst >= 0),
        focus_reject=join(ends, values[focus : focus + 2].min(0) < 0),
        peak=int(worst.max()),
        best=join(ends, worst == worst.max()),
        signature=hashlib.sha256(x.astype("<f8").tobytes() + values.astype("<i4").tobytes()).hexdigest(),
    )


def score(folder, har):
    live = scope(har)
    spans = list(cuts(live))
    meta = json.loads((folder / "groups.json").read_bytes())
    path = folder / "cuts.gz"
    groups = meta["groups"]
    demand(
        meta
        == dict(
            schema="tfcd.cut-held-inputs.v1",
            protocol=PLAN,
            driver=CODE,
            parent=PARENT,
            har=digest(har),
            groups=groups,
            archive=digest(path),
            trace=meta["trace"],
        ),
        "source",
    )
    data = train_data(har)[0][:2]
    history = []
    columns = [[] for _ in spans]
    trace = hashlib.sha256()
    total = 0
    with gzip.open(path, "rb") as tape:
        for seed, batch in zip(HELD, groups, strict=True):
            trials = list(draws(data, seed))
            demand(batch["seed"] == seed and batch["orders"] == [q[2] for q in trials[::2]], "sampling")
            base = [0, 0]
            streams = []
            for j, (n, (payload, y, _)) in enumerate(zip(batch["sizes"], trials, strict=True)):
                demand(len(spans) <= n < 100000, "group")
                raw = tape.read(n * 112)
                demand(len(raw) == n * 112, "short")
                trace.update(raw)
                total += n
                streams.append(read_trial(raw, live, y))
                x = np.frombuffer(payload[-680 * 40 : -680 * 8], "<f8").reshape(680, 4)
                guess = next(votes(x, y, x[:0], lengths=(48,)))[0]
                base[j % 2] += int((np.array(list(map(int, guess)))[60:] == y[60:]).sum())
            for j, col in enumerate(columns):
                col.append((base, [s[j] for s in streams]))
            history.append(
                dict(
                    seed=seed, controls=base, regions=[dict(name=k, span=[a, b]) for _, k, a, b in spans]
                )
            )
        demand(not tape.read(1) and trace.hexdigest() == meta["trace"], "trace")
    panels = [
        analyze(key, a, b, values, HELD) for (_, key, a, b), values in zip(spans, columns, strict=True)
    ]
    return dict(
        schema="tfcd.cut-held.v1",
        protocol=PLAN,
        parent=PARENT,
        tape=meta,
        history=history,
        paths=total,
        panels=panels,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder, args.har))
