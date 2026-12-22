"""Frozen founder protocol. Also runs on a clean a61e875 with PYTHONPATH=src."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

from tfcd.artifacts import SOURCES, fixture
from tfcd.episodes import Centroids
from tfcd.session import AuditSession

SWITCHES = (160, 300, 420, 560)
LIMITS = dict(
    warm_min=0.98,
    window=24,
    detection_min=0.98,
    false_max=0.01,
    recall_loss_max=0.05,
    poison_loss_max=0.03,
    retention_min=0.95,
    slowdown_max=0.15,
    max_c=0.66,
    minimum_long_accuracy=0.97,
)


def recovery(correct):
    for end in range(20, len(correct) + 1):
        if sum(correct[end - 20 : end]) >= 19:
            return end
    return None


def advance(agent, x, reward, tick, replay):
    t = 1 + tick * 1_000_000
    c = agent.observe(x, reward, release_ns=t, entered_ns=t, stamp_ns=t + 10)
    if c.detached or c.tick != tick:
        raise RuntimeError("broken timeline")
    update = agent.update(replay=replay)
    if (tick == 0) != (update is None):
        raise RuntimeError("lost or duplicate transition")
    return c


def founders(models, x, y, *, restart=False, replay=0):
    records = []
    for i, m in enumerate(models):
        a = AuditSession(m)
        reward = None
        correct = []
        for t, v in enumerate(x[i]):
            if restart and t == 128:
                a = AuditSession.restore(m, a.checkpoint())
            c = advance(a, v, reward, t, replay)
            reward = bool(c.action == y[i, t])
            correct.append(reward)
        records.append(
            dict(
                seed=200 + i,
                correct=sum(correct),
                first100=sum(correct[128:228]),
                recovery=[recovery(correct[start : start + 64]) for start in SWITCHES],
            )
        )
    times = [v for r in records for v in r["recovery"]]
    return dict(
        total=len(records) * 680,
        correct=sum(r["correct"] for r in records),
        after128=sum(r["first100"] for r in records),
        recovered=sum(t is not None for t in times),
        slowest=max((t for t in times if t is not None), default=None),
        by_seed=records,
    )


def repeated(models, x, rounds=200, *, guarded=False):
    early = []
    late = []
    missed = 0
    slowest = 0
    for i, m in enumerate(models):
        a = AuditSession(m, guarded=True) if guarded else AuditSession(m)
        reward = None
        for block in range(rounds + 1):
            correct = []
            for j in range(64):
                t = 64 * block + j
                sample = x[i, t % 680]
                c = advance(a, sample, reward, t, 0)
                reward = bool(c.action == (np.argmax(sample[:2]) ^ (block % 2)))
                correct.append(reward)
            if not block:
                continue
            n = recovery(correct)
            if n is None:
                missed += 1
            slowest = max(slowest, n or 65)
            if block <= 20:
                early.append(n or 65)
            if block > rounds - 20:
                late.append(n or 65)

    def summary(v):
        return dict(mean=statistics.mean(v), p95=int(np.quantile(v, 0.95, method="higher")))

    return dict(early=summary(early), late=summary(late), rounds=rounds, missed=missed, slowest=slowest)


def revisit():
    # Independent, synthetic transfer proxy. No access to the unpublished 2,880 original queries.
    rng = np.random.Generator(np.random.PCG64(420407))
    centers = rng.normal(size=(96, 80))
    indices = rng.integers(96, size=100_000)
    train = centers[indices] + rng.normal(scale=0.8, size=(len(indices), 80))
    labels = np.repeat(np.arange(96), 30)
    test = centers[labels] + rng.normal(scale=1.25, size=(2880, 80))
    return indices, train, labels, test


def reference():
    h = hashlib.sha256()
    indices, train, labels, test = revisit()
    for a in (indices, train, labels, test):
        h.update(a.tobytes())
    bank = Centroids(96, 80)
    for i, x in zip(indices, train, strict=True):
        bank.add(int(i), x)
    recent = train[-24:] / np.linalg.norm(train[-24:], axis=1, keepdims=True)
    return dict(
        synthetic=True,
        sha256=h.hexdigest(),
        events=len(indices),
        queries=len(test),
        recent=int(np.sum(indices[-24:][(test @ recent.T).argmax(axis=1)] == labels)),
        correct=sum(bool(bank.choose(x) == i) for x, i in zip(test, labels, strict=True)),
        bytes=bank.nbytes,
    )


def baseline():
    models, x, y = fixture()
    return dict(
        sources=SOURCES,
        limits=LIMITS,
        founders=founders(models, x, y),
        plasticity=repeated(models, x),
        revisit=reference(),
        numpy=np.__version__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = baseline()
    with args.output.open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2)
        f.write("\n")
    result["founders"].pop("by_seed")
    print(json.dumps(result))
