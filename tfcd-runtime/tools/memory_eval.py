"""Paired learning, drift and cold-query evaluations. No labels enter the current decision."""

import argparse
import json
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from learning_eval import LIMITS, SWITCHES, advance, repeated, revisit

from tfcd.artifacts import fixture
from tfcd.consolidation import Archive, ResidualWindow
from tfcd.session import AuditSession


def archive_eval():
    indices, train, labels, test = revisit()
    a = Archive(96, 80)
    sizes = set()
    for j, (i, x) in enumerate(zip(indices, train, strict=True)):
        a.insert(int(i), x)
        if j % 1000 == 0:
            sizes.add(a.nbytes)
    a = Archive.unpack(a.pack())
    count = sum(int(a.choose(x) == i) for i, x in zip(labels, test, strict=True))
    return dict(
        synthetic=True,
        correct=count,
        queries=len(test),
        events=len(train),
        input_bytes=train.nbytes,
        array_sizes=sorted(sizes),
        encoded_bytes=len(a.pack()),
        occupied=int(np.count_nonzero(a.data["count"])),
    )


def drift():
    results = []
    for seed in range(200, 220):
        rng = np.random.default_rng([seed, 9001])
        for d in (0.0, 0.8, 3.0, -3.0):
            arrivals = []
            for _ in range(100):
                w = ResidualWindow(1.0)
                noise = rng.normal(size=24)
                for t, v in enumerate(noise + d, 1):
                    if w.observe(float(v)):
                        arrivals.append(t)
                        break
            results.append(
                dict(
                    seed=seed,
                    shift=d,
                    detected=len(arrivals),
                    trials=100,
                    latest=max(arrivals, default=None),
                )
            )
    return {
        str(d): dict(detected=sum(r["detected"] for r in results if r["shift"] == d), trials=2000)
        for d in (0.0, 0.8, 3.0, -3.0)
    }


def poisoned(m, x, y, guarded, attack):
    # Exactly three repeat outliers for every seven genuine positive proposals.
    a = AuditSession(m, guarded=guarded)
    reward = None
    t = clean = bad = 0
    ctx = 0
    for j in range(550):
        v = x[j]
        c = advance(a, v, reward, t, 0)
        if j == 110:
            ctx = c.context
        t += 1
        reward = bool(c.action == y[j])
        clean += int(reward)
        if attack and reward and clean % 7 == 0:
            for _ in range(3):
                advance(a, np.array([1.2, 0.22, 0.21, 0.0]), reward, t, 0)
                reward = True
                t += 1
                bad += 1
        if clean == 490:
            break
    # Deliver final outcome, with no new outcome for this observation.
    advance(a, x[0], reward, t, 0)
    demand(clean == 490 and (not attack or bad == 210), "bad positive fraction")
    hits = sum(int(a.recall(v, ctx) == int(k)) for v, k in zip(x[580:], y[580:], strict=True))
    return hits, a.write_filter[2]


def retention(m, x, y, mode):
    a = AuditSession(m, guarded=mode == "consolidated")
    reward = None
    ctx = None
    previous = 0
    active = 0
    for j in range(420):
        v = x[j]
        # A and B share cues with opposite rules. C uses a different pair of sensory axes.
        if j >= 300:
            v = v[[2, 3, 0, 1]]
        replay = 0 if mode == "none" else 1 if mode == "replay" else (4 if previous == 2 else 0)
        c = advance(a, v, reward, j, replay)
        active += replay
        previous = c.mode
        reward = bool(c.action == y[j])
        if j == 150:
            ctx = c.context
        if mode == "consolidated" and j in (159, 299, 419):
            a = AuditSession.restore(m, a.checkpoint())
    before = a.checkpoint()
    hits = sum(int(a.recall(v, ctx) == int(k)) for v, k in zip(x[560:], y[560:], strict=True))
    demand(a.checkpoint() == before, "query changed learner")
    return hits, active


def compare():
    m, x, y = fixture()
    results = {
        "limits": LIMITS,
        "archive": archive_eval(),
        "residual": drift(),
        "poison": {},
        "retention": {},
    }
    for guarded in (False, True):
        for attack in (False, True):
            vals = [poisoned(model, x[i], y[i], guarded, attack) for i, model in enumerate(m)]
            results["poison"][f"guard_{guarded}_outliers_{attack}"] = dict(
                hits=sum(z[0] for z in vals),
                queries=2000,
                withheld=sum(z[1] for z in vals),
                clean_positive=9800,
                repeat_outlier_positive=4200 if attack else 0,
            )
    for mode in ("none", "replay", "consolidated"):
        vals = [retention(model, x[i], y[i], mode) for i, model in enumerate(m)]
        results["retention"][mode] = dict(
            correct=sum(z[0] for z in vals), queries=2400, replay_budget=sum(z[1] for z in vals)
        )
    delays = []
    correct = 0
    for i, model in enumerate(m):
        a = AuditSession(model, guarded=True)
        reward = None
        since = None
        prev = 0
        for j, v in enumerate(x[i]):
            c = advance(a, v, reward, j, 0)
            if j in SWITCHES:
                since = j
            if since is not None and prev != c.context:
                delays.append(j - since)
                since = None
            prev = c.context
            reward = bool(c.action == y[i, j])
            correct += int(reward)
    results["context_switch"] = {
        "within24": sum(v <= 24 for v in delays),
        "total": 80,
        "max": max(delays, default=None),
        "correct": correct,
        "observations": 13600,
    }
    results["plasticity"] = repeated(m, x, guarded=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare()
    print(json.dumps(result))
    save(args.output, result)
