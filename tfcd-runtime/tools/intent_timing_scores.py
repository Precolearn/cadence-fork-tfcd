"""Separate benefit from timing, exposure and a one-loss stopping rule."""

import argparse
import gzip
import hashlib
import json
from fractions import Fraction
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
from disagreement_route_scores import BANDS, WIDTH, WORLDS
from fault_eval import demand, save
from live_context_eval import ROOT

from tfcd.artifacts import digest

PLAN = "88a25e2eaddde72ad254b13d41a434ee6fa877ec3e68e1146d9032c94850ed0c"
PARENT = "0595fcf64d4f93722cc7129e849fcf58e3c51e9e3ab326df91336ec9c2b2e3de"
PRIOR = ROOT / "research/evidence/disagreement-route.json"
TAGS = ("own", "order", "model", "half", "other")


@lru_cache(maxsize=32768)
def chance(wins, n, draws):
    demand(0 <= wins <= n and 0 <= draws <= n, "count")
    good = value = 0
    total = comb(n, wins)
    for up in range(max((draws + 1) // 2, draws - n + wins), min(wins, draws) + 1):
        count = (comb(draws, up) - comb(draws, up + 1)) * comb(n - draws, wins - up)
        good += count
        value += count * (2 * up - draws + 1)
    return (
        Fraction(good, total),
        Fraction(value - total, total),
        Fraction((2 * wins - n) * draws, n or 1),
    )


def intents(margin, level):
    demand(level in (1, 2), "threshold")
    out = np.zeros_like(margin, dtype=bool)
    current = np.zeros(margin.shape[:-1], bool)
    balance = np.zeros_like(current, dtype=np.int8)
    for t in range(margin.shape[-1]):
        out[..., t] = current
        delta = np.where(current, -margin[..., t], margin[..., t])
        balance = np.maximum(0, balance + delta)
        change = balance >= level
        current ^= change
        balance[change] = 0
    return out


def move(trains):
    return (
        trains,
        np.roll(trains, -1, axis=0),
        np.roll(trains, -1, axis=1),
        np.roll(trains, 310, axis=3),
        trains[:, :, ::-1],
    )


def record(margin, intent):
    active = intent & (margin != 0)
    changes = np.where(active, margin, 0)
    path = changes.cumsum(axis=-1, dtype=np.int16)
    failed = path < 0
    locked = np.maximum.accumulate(failed, axis=-1)
    final = path[..., -1]
    spent = locked[..., -1]
    paid = np.where(spent, -1, final)
    first = failed.argmax(-1)
    early = (
        np.take_along_axis((margin != 0).cumsum(-1, dtype=np.int16), first[..., None], axis=-1)[..., 0]
        <= 10
    ) & spent
    calls = active.sum(-1)
    used = calls - (active & locked).sum(-1) + spent
    return np.stack((final, paid, calls, used, spent, early, final - paid), axis=-1)


def totals(events):
    views = []
    for s in (0, 1):
        count = events[:, :, s].sum(1)
        views.append([int(count.sum()), int(count.min()), int((count < 0).sum())])
    return dict(free=views[0], capped=views[1], cost=events[:, :, 2:].sum((0, 1)).tolist())


def compare(x, y):
    return [int((x < y).sum()), int((x == y).sum()), int((x > y).sum())]


def fractions(items):
    return [[v.numerator, v.denominator] for v in items]


def describe(margin, events, slot, ref):
    current, other = events[:2]
    paired = [compare(current[:, :, s], other[:, :, s]) for s in (0, 1)]
    pooled = current[:, :, :2].sum(1)
    demand(pooled.tolist() == [[row[slot + 2], row[slot]] for row in ref["groups"]], "published gains")
    counts = (margin != 0).sum(-1)
    good = (margin > 0).sum(-1)
    data = [
        chance(int(w), int(n), int(k))
        for w, n, k in zip(good.flat, counts.flat, current[:, :, 2].flat, strict=True)
    ]
    blind = list(map(sum, zip(*data, strict=True)))
    arm = {tag: totals(e) for tag, e in zip(TAGS, events, strict=True)}
    passes = all(int(pooled[:, s].sum()) > max(blind[2 - s], int(other[:, :, s].sum())) for s in (0, 1))
    return dict(history=arm, uniform=fractions(blind), paired=paired, value=passes)


def evaluate(raw, refs, stamp):
    data = np.unpackbits(np.frombuffer(raw, "u1"), bitorder="little").reshape(-1, 20, 2, 5, 680)[..., 60:]
    a, k, y = data[:, :, :, 0], data[:, :, :, 1], data[:, :, :, 4]
    gain = (a == y).astype(np.int8) - (k == y).astype(np.int8)
    result = {}
    for w, world in enumerate(WORLDS):
        wrong = a[:, :, w] != y[:, :, w]
        also_wrong = k[:, :, w] != y[:, :, w]
        result[world] = dict(errors=[int(wrong.sum()), int((wrong & also_wrong).sum())])
    for label, level, slot in (("two", 2, 4), ("last", 1, 5)):
        plans = intents(gain, level)
        stamp.update(np.packbits(plans, axis=-1, bitorder="little").tobytes())
        events = [record(gain, mask) for mask in move(plans)]
        for e in events:
            stamp.update(e.astype("<i2").tobytes())
        for w, world in enumerate(WORLDS):
            result[world][label] = describe(
                gain[:, :, w], [x[:, :, w] for x in events], slot, refs[world]
            )
    return result


def score(folder):
    demand(
        digest(ROOT / "research/INTENT_TIMING_PROTOCOL.md") == PLAN and digest(PRIOR) == PARENT,
        "protocol",
    )
    report = json.loads(PRIOR.read_bytes())
    path = folder / "proposals.gz"
    demand(
        digest(path) == report["tape"]["archive"]
        and json.loads((folder / "groups.json").read_bytes()) == report["tape"],
        "tape",
    )
    stamp = hashlib.sha256()
    panels = {}
    with gzip.open(path, "rb") as f:
        for title, start, stop in BANDS:
            raw = f.read(WIDTH * (stop - start))
            demand(len(raw) == WIDTH * (stop - start), "pair")
            panels[title] = evaluate(raw, report["panels"][title], stamp)
            print(title, flush=True)
        demand(not f.read(1), "surplus")
    return dict(
        schema="tfcd.intent-timing.v1",
        protocol=PLAN,
        parent=PARENT,
        trace=stamp.hexdigest(),
        cost=["planned", "used", "stopped", "early", "missed"],
        uniform=["survivors", "capped", "free"],
        panels=panels,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    save(a.output, score(a.folder))
