"""Fit on even owners and seal forecasts for odd owners before any evaluation labels are used."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from fork_forecast_eval import CODE, PARENT, PLAN, SIZE, TRIALS, VERSIONS, anchors, inputs, world

from tfcd.artifacts import digest, fixture

HORIZONS = (42, 1, 5, 20, 100)
OBS = [
    "time",
    "mixed",
    "recent",
    "checks8",
    "errors8",
    "errors32",
    "outstanding",
    "used",
    "admitted",
    "alert",
    "cell",
]


def histories(folder):
    inputs()
    tape = folder / "forks.gz"
    meta = json.loads((folder / "forks.json").read_bytes())
    n = len(TRIALS) * len(VERSIONS)
    with gzip.open(tape, "rb") as f:
        b = f.read(SIZE * n + 1)
    demand(
        len(b) == n * SIZE
        and meta
        == dict(
            schema="tfcd.fork-forecast-raw.v1",
            protocol=PLAN,
            driver=CODE,
            parent=PARENT,
            trace=hashlib.sha256(b).hexdigest(),
            archive=digest(tape),
        ),
        "tape",
    )
    a = np.frombuffer(b, "u1").reshape(2, 320, SIZE)
    return a[:, :, :680], a[:, :, 680:].reshape(2, 320, 24, 5, 100), meta


def visible(past, mixed, local):
    # Outcomes occupy their actual delivery ticks, four after the corresponding issue.
    t = len(past)
    asked = (past & 2) > 0
    failed = asked[-36:-4] & ((past[-32:] & 64) == 0)
    m = int(failed.sum())
    n = int(failed[-8:].sum())
    checked = int(asked[-12:-4].sum())
    key = 8 * min(n, 2) + 4 * (m >= 3) + 2 * (mixed != local) + (checked >= 4)
    return [
        t,
        mixed,
        local,
        checked,
        n,
        m,
        int(asked[-4:].sum()),
        int(asked.sum()),
        int(np.count_nonzero(past & 32)),
        int(n >= 2),
        key,
    ]


def snapshots(rows):
    result = []
    for row, (p, i, _) in zip(rows, TRIALS, strict=True):
        points = []
        for when in anchors(p, i):
            pair = []
            for lag in (0, 32):
                t = int(when) - lag
                pair.append(visible(row[:t], int(row[t] >> 3) & 1, int(row[t] >> 4) & 1))
            points.append(pair)
        result.append(points)
    obs = np.array(result, "<i2")
    demand(
        np.all(obs[::4, 16] == obs[:, 16].reshape(-1, 4, 2, len(OBS)).transpose(1, 0, 2, 3)),
        "shared prefix at 160",
    )
    demand(np.array_equal(obs[1::4, 20], obs[2::4, 20]), "shared prefix at 172")
    return obs


def train_targets(paths, features, trial_ids, x):
    outcomes = []
    for k in trial_ids:
        phase, i, name = TRIALS[k]
        demand(i % 2 == 0, "training owner")
        labels = world(phase, i, name, x[i])
        slots = features[k, :16, 0, 0]
        correct = (paths[k, :16, :3] & 1) == labels[slots[:, None] + np.arange(100)][:, None, :]
        count = correct.cumsum(2)
        asked = ((paths[k, :16, :3] & 2) > 0).cumsum(2)
        results = []
        for h in HORIZONS:
            hits = count[:, :, h - 1]
            net = 4 * (hits[:, 2] - hits[:, 0]) - asked[:, 2, h - 1] + asked[:, 0, h - 1]
            results.append(np.stack((10 * (h - hits[:, 0]) > h, net > 0, net < 0, net), axis=-1))
        outcomes.append(np.stack(results, axis=1))
    return np.concatenate(outcomes)


def parameters(tags, targets):
    demand(len(tags) == len(targets) > 0 and ((tags >= 0) & (tags < 24)).all(), "cells")
    result = []
    for k in [-1, *range(24)]:
        sample = targets if k < 0 else targets[tags == k]
        result.append([len(sample), sample.sum(0).tolist()])
    return result


def table(fit):
    # Integer numerators and denominators avoid any threshold ambiguity at equality.
    n, s = fit[0]
    numer = np.array(s) + np.array([1, 1, 1, 0])
    denom = np.broadcast_to([n + 2, n + 2, n + 2, n], numer.shape)
    records = [np.stack((numer, denom), axis=2)]
    for count, totals in fit[1:]:
        records.append(np.stack((np.asarray(totals) * denom + 8 * numer, (count + 8) * denom), axis=2))
    return np.array(records, dtype="<i8")


def checksum(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def fit(rows, paths, x):
    obs = snapshots(rows)
    train = [k for k, (_, i, _) in enumerate(TRIALS) if i % 2 == 0]
    values = train_targets(paths, obs, train, x)
    parameters_by_cell = parameters(obs[train, :16, 0, -1].ravel(), values)
    fractions = table(parameters_by_cell)
    return dict(
        parameters=parameters_by_cell,
        observations=checksum(obs),
        predictions=checksum(fractions[1 + obs[:, :, :, -1]]),
        targets=checksum(values.astype("<i4")),
    )


def seal(folder):
    rows, paths, meta = histories(folder)
    x = fixture()[1]
    result = [fit(r, t, x) for r, t in zip(rows, paths, strict=True)]
    return dict(
        schema="tfcd.fork-forecast-lock.v1", tape=meta, fields=OBS, horizons=list(HORIZONS), models=result
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    save(a.output, seal(a.folder))
