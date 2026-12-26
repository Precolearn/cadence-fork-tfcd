"""Compare preallocated disagreement slots, keeping every participant in the denominator."""

import argparse
import gzip
import hashlib
import json
from functools import lru_cache
from math import comb, factorial, perm
from pathlib import Path

import numpy as np
from disagreement_route_scores import BANDS, WIDTH, WORLDS
from fault_eval import demand, save
from intent_timing_scores import chance, intents
from live_context_eval import ROOT

from tfcd.artifacts import digest

PLAN = "1fb939e53216832f48eb295b3ccd960993ba3205e10a33b6e96e0e3c2e438ad3"
PARENT = "32914f370c293bd3dd5a4016d96c660db06d90dd32e79a87f396e310187815b2"
ORIGINAL = "0595fcf64d4f93722cc7129e849fcf58e3c51e9e3ab326df91336ec9c2b2e3de"
PRIOR = ROOT / "research/evidence/zero-point.json"
POLICIES = ("block", "last", "global", "first", "end", "front", "back", "next_block", "next_global")
BASELINES = ("block", "chronological", "shuffled")
MASS = (4**8, comb(32, 8), perm(32, 8))
FIELDS = (
    "free",
    "paid",
    "stopped",
    "voluntary",
    "forced",
    "blank_v",
    "blank_f",
    "used_v",
    "used_f",
    "free_v",
    "free_f",
    "paid_v",
    "paid_f",
)


def opportunities(block):
    x = np.unpackbits(np.frombuffer(block, "u1"), bitorder="little").reshape(-1, 20, 2, 5, 680)[..., 60:]
    a, k, y = x[:, :, :, 0], x[:, :, :, 1], x[:, :, :, 4]
    v = (a != k).reshape(-1, 620)
    gain = np.where(a == y, 1, -1).reshape(-1, 620)
    ranks = v.cumsum(1, dtype=np.int16)
    mask = v & (ranks <= 32)
    out = np.zeros((len(v), 32), dtype=np.int8)
    i, j = np.nonzero(mask)
    out[i, ranks[i, j] - 1] = gain[i, j]
    return out.reshape(-1, 20, 2, 32)


def allocate(wish, span):
    demand(span in (4, 32) and wish.shape[-1] == 32, "shape")
    out = np.zeros_like(wish, dtype="u1")
    for start in range(0, 32, span):
        left = np.full(len(wish), span // 4, dtype=np.int8)
        for k in range(span):
            must = left == span - k
            pick = (left > 0) & (must | wish[:, start + k])
            out[:, start + k] = pick.astype("u1") + must
            left -= pick
        demand(not left.any(), "unfilled")
    return out


def schedules(values):
    intent = intents(values, 2)
    remote = np.roll(intent.reshape(-1, 20, 32), -1, axis=0).reshape(-1, 32)
    main = allocate(intent, 4)
    slots = np.arange(32)
    fixed = [
        np.broadcast_to(q, main.shape).astype("u1")
        for q in (slots % 4 == 0, slots % 4 == 3, slots < 8, slots >= 24)
    ]
    return [
        main,
        allocate(intents(values, 1), 4),
        allocate(intent, 32),
        *fixed,
        allocate(remote, 4),
        allocate(remote, 32),
    ]


def payments(values, choices):
    demand(np.all((choices != 0).sum(1) == 8), "quota")
    earned = values * (choices != 0)
    balance = earned.cumsum(1)
    blocked = np.maximum.accumulate(balance < 0, axis=1)
    ok = np.ones_like(blocked)
    ok[:, 1:] = ~blocked[:, :-1]
    paid = (earned * ok).sum(1)
    demand((paid >= -1).all(), "floor")
    details = [balance[:, -1], paid, blocked[:, -1]]
    for weights in (1, values == 0, (values != 0) & ok, values, values * ok):
        for code in (1, 2):
            details.append(((choices == code) * weights).sum(1))
    return np.stack(details, 1).astype("<i2")


def count_alive(x, by_block):
    n, width = x.shape
    demand(0 < width <= 32 and width % 4 == 0, "slots")
    quota = width // 4
    levels = np.arange(quota + 1)
    states = np.zeros((quota + 1, n, quota + 1), dtype=np.int64)
    states[0, :, 0] = 1

    def advance(prev, d):
        out = np.zeros_like(prev)
        gain = d > 0
        loss = d < 0
        out[gain, 1:] = prev[gain, :-1]
        out[loss, :-1] = prev[loss, 1:]
        out[d == 0] = prev[d == 0]
        return out

    if by_block:
        for i in range(quota):
            for j in range(4):
                states[i + 1] += advance(states[i], x[:, i * 4 + j])
        denom = 4**quota
    else:
        for i in range(width):
            for k in range(min(i + 1, quota), 0, -1):
                states[k] += advance(states[k - 1], x[:, i])
        denom = comb(width, quota)
    final = states[-1]
    return np.stack([final.sum(1), final @ (levels + 1) - denom, x.sum(1) * (denom // 4)], axis=1)


@lru_cache(maxsize=1024)
def permuted(plus, minus, total=32):
    observed = plus + minus
    draws = total // 4
    missing = total - observed
    numerators = [0, 0, 0]
    for k in range(max(0, draws - missing), min(draws, observed) + 1):
        scale = comb(observed, k) * comb(missing, draws - k) * factorial(draws)
        for i, prob in enumerate(chance(plus, observed, k)):
            delta = prob * scale
            demand(delta.denominator == 1, "multiplicity")
            numerators[i] += delta.numerator
    return numerators


def reference(values):
    up = (values > 0).sum(1)
    down = (values < 0).sum(1)
    values_null = np.array(
        [permuted(int(w), int(losses)) for w, losses in zip(up, down, strict=True)], dtype="<i8"
    )
    return [count_alive(values, True), count_alive(values, False), values_null]


def describe(data, blind, subset):
    scores = {k: v[subset].sum(axis=0).tolist() for k, v in zip(POLICIES, data, strict=True)}
    expected = {k: v[subset].sum(axis=0).tolist() for k, v in zip(BASELINES, blind, strict=True)}
    good = bool(subset.any()) and all(
        scores["block"][k] * MASS[0] > expected["block"][2 - k]
        and all(scores["block"][k] > scores[alt][k] for alt in ("next_block", "first", "end"))
        for k in (0, 1)
    )
    return dict(paths=int(subset.sum()), policy=scores, null=expected, pass_timing=good)


def study(values, stamp):
    full = values[:, -1] != 0
    stamp.update(values.tobytes())
    data = []
    for pick in schedules(values):
        stats = payments(values, pick)
        stamp.update(pick.tobytes())
        stamp.update(stats.tobytes())
        data.append(stats)
    blind = reference(values)
    for arr in blind:
        stamp.update(arr.astype("<i8").tobytes())
    return dict(
        all=describe(data, blind, np.ones_like(full)),
        complete=describe(data, blind, full),
        missing=int((values == 0).sum()),
        fewest=int((values != 0).sum(1).min()),
    )


def panels(previous, extra):
    demand(
        digest(PRIOR) == PARENT and digest(PRIOR.with_name("disagreement-route.json")) == ORIGINAL,
        "prior",
    )
    for base, path, spans in [
        (previous, PRIOR.with_name("disagreement-route.json"), BANDS),
        (extra, PRIOR, [("held", 1032, 1544)]),
    ]:
        meta = json.loads(path.read_bytes())["tape"]
        tape = base / "proposals.gz"
        demand(
            json.loads((base / "groups.json").read_bytes()) == meta and digest(tape) == meta["archive"],
            "sealed",
        )
        with gzip.open(tape, "rb") as stream:
            for key, first, last in spans:
                body = stream.read((last - first) * WIDTH)
                demand(len(body) == (last - first) * WIDTH, "rows")
                yield key, body
            demand(not stream.read(1), "extra")


def score(previous, extra):
    demand(digest(ROOT / "research/INTENT_QUOTA_PROTOCOL.md") == PLAN, "protocol")
    book = {}
    stamp = hashlib.sha256()
    for key, body in panels(previous, extra):
        block = opportunities(body)
        book[key] = {
            world: study(block[:, :, w].reshape(-1, 32), stamp) for w, world in enumerate(WORLDS)
        }
        print(key, flush=True)
    return dict(
        schema="tfcd.intent-quota.v1",
        protocol=PLAN,
        parent=PARENT,
        original=ORIGINAL,
        trace=stamp.hexdigest(),
        fields=list(FIELDS),
        mass=dict(zip(BASELINES, MASS, strict=True)),
        numerators=["alive", "paid", "free"],
        panels=book,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("extra", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    save(a.output, score(a.previous, a.extra))
