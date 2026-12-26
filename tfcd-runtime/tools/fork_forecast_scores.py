"""Score the sealed forecasts, separate reliability from intervention effect, report every veto."""

import argparse
import json
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from fork_forecast_eval import ARMS, TRIALS, VERSIONS
from fork_forecast_fit import HORIZONS, checksum, histories, seal, snapshots, table
from fork_forecast_metrics import MEASURES, outcomes

from tfcd.artifacts import digest, fixture

SELECTIONS = ("both", "alarm", "risk", "delayed", "random", "none")
TOTALS = [
    "hits",
    "queries",
    "admitted",
    "pending",
    "net4",
    "prefix",
    "positive",
    "negative",
    "tied",
    "below",
]


def loss(event, p):
    demand(np.all((p > 0) & (p < 1)), "probability")
    logs = np.where(event, -np.log(p), -np.log1p(-p))
    return [round(float(np.mean((event - p) ** 2)), 9), round(float(logs.mean()), 9)]


def reliability(event, forecasts):
    current, late, prior, warned = forecasts
    score = {
        name: loss(event, p)
        for name, p in (
            ("cells", current),
            ("delayed", late),
            ("constant", prior),
            ("warning", np.where(warned, 0.9, 0.1)),
        )
    }
    bins = []
    for k in range(10):
        use = np.floor(current * 10) == k
        if use.any():
            bins.append([k, int(use.sum()), int(event[use].sum()), round(float(current[use].mean()), 9)])
    improved = all(
        s < min(v, u) for s, v, u in zip(score["cells"], score["constant"], score["delayed"], strict=True)
    )
    return dict(
        events=int(event.sum()),
        n=event.size,
        scores=score,
        bins=bins,
        false_alarm=int((warned & ~event).sum()),
        missed=int((~warned & event).sum()),
        improved=improved,
    )


def describe(a):
    # Unit is a fork. Multiple forks within a history are not independent observations.
    net = a[..., 5].ravel()
    return [
        *map(int, a.reshape(-1, 6).sum(0)[[0, 1, 2, 3, 5]]),
        int(a[..., 4].min()),
        int((net > 0).sum()),
        int((net < 0).sum()),
        int((net == 0).sum()),
        int((a[..., 4] < -1).sum()),
    ]


def value(a):
    scores = {arm: describe(a[:, :, i]) for i, arm in enumerate(ARMS)}
    b = a[:, :, 3, 5].astype(int)
    d = a[:, :, 4, 5].astype(int)
    c = a[:, :, 2, 5].astype(int)
    split = [int(q.sum()) for q in (b, d, c - b - d, c)]
    return dict(arms=scores, parts=split, rows=checksum(a.astype("<i2")))


def first(mask):
    return np.where(mask.any(1), mask.argmax(1), -1)


def choose(scores, warned, slots):
    risk, gain, loss_prob, amount = np.moveaxis(scores, -1, 0)
    suspect = risk >= 0.25
    both = suspect & (gain > loss_prob) & (amount > 0)
    return dict(
        both=first(both[:, :, 0]),
        alarm=first(warned),
        risk=first(suspect[:, :, 0]),
        delayed=first(both[:, :, 1]),
        random=slots,
        none=np.full(len(slots), -1),
    )


def policy(a, selection, groups, times):
    # No action means zero increment. Never roll hypothetical wins into later decisions.
    out = np.zeros((len(a), 9), "<i2")
    ix = np.flatnonzero(selection >= 0)
    loc = selection[ix]
    sample = a[ix, loc]
    effect = sample[:, 2].copy()
    effect[:, :4] -= sample[:, 0, :4]
    out[ix, :6] = effect
    out[ix, 6] = 1
    out[ix, 7] = times[ix, loc]
    out[ix, 8] = loc
    net = out[:, 5]
    panel = describe(out[:, :6])
    panel[8] -= len(a) - len(ix)
    return dict(
        chosen=len(ix),
        metrics=panel,
        phase=np.bincount(groups[:, 0], net, minlength=4).astype(int).tolist(),
        founder=np.bincount(groups[:, 1] // 2, net, minlength=10).astype(int).tolist(),
        scene=np.bincount(groups[:, 2], net, minlength=4).astype(int).tolist(),
        selection=checksum(out),
    )


def partition(a, h, p, prior, warn):
    events = (10 * (h - a[:, :, 0, 0]) > h, a[:, :, 2, 5] > 0)
    prediction = [
        reliability(event, (p[:, :, 0, k], p[:, :, 1, k], np.full(event.shape, prior[k]), warn))
        for k, event in enumerate(events)
    ]
    net = a[:, :, 2, 5].astype(float)
    means = [p[:, :, 0, 3], p[:, :, 1, 3], np.full(net.shape, prior[3])]
    return dict(
        risk=prediction[0],
        gain=prediction[1],
        net4_mse=[round(float(np.mean((net - v) ** 2)), 9) for v in means],
        effect=value(a),
    )


def assess(a, obs, params, h, j, groups, slots):
    fractions = table(params)
    probabilities = fractions[:, :, :, 0] / fractions[:, :, :, 1]
    p = probabilities[1 + obs[:, :, :, -1], j]
    warning = obs[:, :, 0, -2].astype(bool)
    points = partition(a[:, :16], h, p[:, :16], probabilities[0, j], warning[:, :16])
    special = partition(a[:, 16:], h, p[:, 16:], probabilities[0, j], warning[:, 16:])
    selected = choose(p[:, :16], warning[:, :16], slots)
    policies = {key: policy(a[:, :16], selected[key], groups, obs[:, :16, 0, 0]) for key in SELECTIONS}
    main = policies["both"]
    tests = dict(
        risk=points["risk"]["improved"],
        gain=points["gain"]["improved"],
        net=all(main["metrics"][4] > v["metrics"][4] for k, v in policies.items() if k != "both"),
        phases=min(main["phase"]) >= 0,
        founders=min(main["founder"]) >= 0,
        floor=main["metrics"][5] >= -1,
    )
    return dict(
        h=h, sample=points, fixed=special, policies=policies, checks=tests, advance=all(tests.values())
    )


def measure(rows, paths, params, x):
    ids = [k for k, (_, i, _) in enumerate(TRIALS) if i % 2 == 1]
    owners = np.array([[*TRIALS[k][:2], k % 4] for k in ids])
    slots = np.array([np.random.default_rng([271228, p, i]).integers(16) for p, i, _ in owners])
    obs = snapshots(rows)
    effect = outcomes(rows, paths, obs[:, :, 0, 0], x)
    result = [
        assess(effect[ids, :, j], obs[ids], params, h, j, owners, slots) for j, h in enumerate(HORIZONS)
    ]
    main = effect[ids, :16, 0, 2, 5]
    reverse = []
    for j in range(len(HORIZONS)):
        other = effect[ids, :16, j, 2, 5]
        reverse.append([int(((main > 0) & (other < 0)).sum()), int(((main < 0) & (other > 0)).sum())])
    return dict(outcomes=checksum(effect), panels=result, signs=reverse)


def score(folder, lock):
    fitted = json.loads(lock.read_bytes())
    demand(fitted == seal(folder), "frozen model")
    rows, paths, _ = histories(folder)
    x = fixture()[1]
    versions = {
        m: measure(r, t, b["parameters"], x)
        for m, r, t, b in zip(VERSIONS, rows, paths, fitted["models"], strict=True)
    }
    return dict(
        schema="tfcd.fork-forecast.v1",
        lock=digest(lock),
        measures=MEASURES,
        columns=TOTALS,
        versions=versions,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "lock", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    save(a.output, score(a.folder, a.lock))
