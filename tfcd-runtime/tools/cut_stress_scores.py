"""Stress one surviving family against every frozen order and locate prefix vetoes."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from check_context_lock import votes
from cut_elimination_eval import CODE, WORLDS, cuts, draws, read_trial
from cut_held_scores import join
from cut_stress_eval import BATCHES, MID, PARENT, PLAN, SEEDS, scope
from fault_eval import demand, save
from live_context_eval import train_data

from tfcd.artifacts import digest


def analyze(label, lo, hi, columns, seeds):
    demand(len(columns) == len(seeds) and len(seeds) > 0, "batches")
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
    last = values.reshape(len(seeds), 2, -1).min(1)
    live = np.minimum.accumulate(last, axis=0) >= 0
    stops = np.nonzero(~live.any(axis=1))[0]
    first = int(stops[0]) if len(stops) else None
    before = None if first is None else join(ends, live[first - 1] if first else np.ones(len(x), bool))
    records = [
        [a, b, int(d), seeds[k // 2], WORLDS[k % 2], int(n)]
        for a, b, d, k, n in zip(ends[:-1], ends[1:], worst, idx, rejected, strict=True)
    ]
    return dict(
        name=label,
        span=[lo, hi],
        records=records,
        survive=join(ends, worst >= 0),
        veto=None if first is None else [first + 1, seeds[first], before, join(ends, last[first] < 0)],
        peak=int(worst.max()),
        best=join(ends, worst == worst.max()),
        signature=hashlib.sha256(x.astype("<f8").tobytes() + values.astype("<i4").tobytes()).hexdigest(),
    )


def score(folder, har, immediate):
    prior = json.loads(immediate.read_bytes())
    seen = {k for j in BATCHES for k in prior["cells"][str(j)]["inputs"]}
    demand(len(seen) == 5280 and prior["har"] == digest(har), "prior orders")
    live = scope(har)
    spans = list(cuts(live))
    meta = json.loads((folder / "groups.json").read_bytes())
    path = folder / "cuts.gz"
    groups = meta["groups"]
    demand(
        meta
        == dict(
            schema="tfcd.cut-stress-inputs.v1",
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
        for seed, batch in zip(SEEDS, groups, strict=True):
            trials = list(draws(data, seed))
            demand(batch["seed"] == seed and batch["orders"] == [q[2] for q in trials[::2]], "sampling")
            base = [0, 0]
            streams = []
            at_mid = []
            seen.update(batch["orders"])
            for j, (n, (payload, y, _)) in enumerate(zip(batch["sizes"], trials, strict=True)):
                demand(len(spans) <= n < 100000, "group")
                raw = tape.read(n * 112)
                demand(len(raw) == n * 112, "short")
                trace.update(raw)
                total += n
                streams.append(read_trial(raw, live, y))
                x = np.frombuffer(payload[-680 * 40 : -680 * 8], "<f8").reshape(680, 4)
                guess = next(votes(x, y, x[:0], lengths=(48,)))[0]
                reference = int((np.array(list(map(int, guess)))[60:] == y[60:]).sum())
                base[j % 2] += reference
                left, correct = streams[-1][0]
                at_mid.append(int(correct[np.searchsorted(left, MID, side="right") - 1]) - reference)
            for j, col in enumerate(columns):
                col.append((base, [s[j] for s in streams]))
            history.append(
                dict(
                    seed=seed,
                    paired=[at_mid[::2], at_mid[1::2]],
                    controls=base,
                    regions=[dict(name=k, span=[a, b]) for _, k, a, b in spans],
                )
            )
        demand(not tape.read(1) and trace.hexdigest() == meta["trace"], "trace")
    demand(len(seen) == (len(SEEDS) + len(BATCHES)) * 20, "order reuse")
    ((_, name, lo, hi),) = spans
    band = analyze(name, lo, hi, columns[0], SEEDS)
    return dict(
        schema="tfcd.cut-stress.v1",
        protocol=PLAN,
        parent=PARENT,
        tape=meta,
        paths=total,
        history=history,
        band=band,
        midpoint=MID,
        panels=midpoint(history),
    )


def midpoint(history):
    panel = []
    for start in range(0, len(history), 64):
        group = history[start : start + 64]
        rows = {}
        for idx, w in enumerate(WORLDS):
            diffs = np.array([v["paired"][idx] for v in group])
            scores = diffs.sum(1)
            rows[w] = [
                int(scores.sum()),
                int(scores.min()),
                group[int(scores.argmin())]["seed"],
                int((scores < 0).sum()),
                diffs.min(1).tolist(),
            ]
        panel.append(rows)
    return panel


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["folder", "har", "immediate", "output"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder, args.har, args.immediate))
