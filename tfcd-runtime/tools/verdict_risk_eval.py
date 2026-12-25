"""Bound damage after settling votes, keeping the actual rescheduled branch after one mistake."""

import argparse
import gzip
import hashlib
import json
import struct
from functools import lru_cache
from math import prod
from pathlib import Path

import numpy as np
from ballot_risk_eval import LIMITS, RATES, SCALE, all_rates, events, joint
from fault_eval import demand
from review_window_eval import timely
from rotation_eval import LAYOUTS, ROOT, clock, sources
from single_fault_scores import read_family

from tfcd.artifacts import digest, fixture, write

DESIGN = "a0aa8746b4bcfddddd861beb5b46a0974348809c9d4c77cb2605082a78d65686"
PARENT = "12160f7534a8048248de217af6d46cee26112469fd08d00226c2ad76f3b6f9e3"
PREVIOUS = "85361ca9d2bb403fb6d408ca30ed898fca2d11f4b3c4cdbd6369da9d1be4c3dd"
D = 10**6
DEN = D**3
UNIT = 10**30
COLUMNS = ["iid_lo", "iid_hi", "conditional_lo", "conditional_hi", "shared_lo", "shared_hi"]


def risks(p):
    demand(0 <= p <= D, "rate")
    return (p**2 * (2 * D - p), p * D**2 + (D - p) * p**2, p**2 * (3 * D - 2 * p))


@lru_cache(maxsize=16384)
def survival(u, n):
    return UNIT * (DEN - u) ** n // DEN**n


@lru_cache(maxsize=32768)
def tail(p, counts):
    # Lower bounds on no further mistaken settlement, on this particular branch.
    separate = prod(survival(u, n) for u, n in zip(risks(p), counts, strict=True)) // UNIT**2
    return separate, survival(p * D**2, sum(counts))


def branch_types(q, right, sites):
    # Only negative *settlements* are remembered, not the raw first or second vote.
    asked = q.astype(bool)
    reports = right.copy()
    reports[np.arange(1, len(right)), sites] ^= True
    order = np.cumsum(asked, axis=1, dtype=np.int16)
    newest = np.maximum.accumulate(np.where(asked & ~reports, order, -100), axis=1)
    recent = np.zeros_like(asked)
    recent[:, 1:] = order[:, 1:] - newest[:, :-1] <= 3
    types = np.where(recent, 2, ~right).astype("u1")
    clean = types[0, sites]
    later = asked[1:] & (np.arange(q.shape[1]) > sites[:, None])
    count = np.column_stack([((types[1:] == k) & later).sum(1) for k in range(3)])
    demand(np.array_equal(count.sum(1), asked[1:].sum(1) - np.arange(1, len(q))), "suffix coverage")
    return clean.tolist(), list(map(tuple, count.tolist()))


def profile(batch, truth, hold, cuts):
    a, q, frozen = batch.transpose(1, 0, 2)
    sites = np.flatnonzero(q[0])
    right = a == truth
    classes, suffix = branch_types(q, right, sites)
    recovered = timely(right, cuts)
    held = (frozen == hold).sum(1)
    loss = ~recovered.all(1) | (held < held[0])
    witness = None
    if not loss[0] and loss[1:].any():
        j = int(loss[1:].argmax())
        t = int(sites[j])
        witness = dict(
            time=t,
            category=classes[j],
            correct=bool(right[0, t]),
            prior=recovered[0].tolist(),
            observed=recovered[j + 1].tolist(),
            held=[int(held[0]), int(held[j + 1])],
        )
    return (bool(loss[0]), tuple(zip(classes, suffix, loss[1:].tolist(), strict=True))), witness


def bounds(lost, paths, p):
    per_vote = risks(p)
    shared = p * D**2
    a = b = c = d = e = f = int(lost) * UNIT
    for mode, counts, bad in reversed(paths):
        u = per_vote[mode]
        v, w = tail(p, counts)
        low, high = (v, UNIT) if bad else (0, UNIT - v)
        lo, hi = (w, UNIT) if bad else (0, UNIT - w)
        a = ((DEN - u) * a + u * low) // DEN
        b = ((DEN - u) * b + u * high + DEN - 1) // DEN
        if bad:
            c += (UNIT - c) * u // DEN
        d += (max(0, high - d) * u + DEN - 1) // DEN
        e = ((DEN - shared) * e + shared * lo) // DEN
        f = ((DEN - shared) * f + shared * hi + DEN - 1) // DEN
    demand(0 <= a <= b <= d <= UNIT and a <= c <= d and 0 <= e <= f <= UNIT, "person interval")
    return a, b, c, d, e, f


@lru_cache(maxsize=512)
def series(lost, paths):
    return [bounds(lost, paths, p) for p in RATES]


def combine(group):
    top = UNIT ** len(group)
    rows = []
    for parts in zip(*group, strict=True):
        values = []
        for i, items in enumerate(zip(*parts, strict=True)):
            raw = top - prod(UNIT - x for x in items)
            values.append((raw * SCALE + (top - 1 if i % 2 else 0)) // top)
        rows.append(values)
    return rows


def envelope(groups, allowed):
    if not allowed:
        return None
    rows = []
    for i in range(len(RATES)):
        row = []
        for j in range(6):
            k = max(allowed, key=lambda k: groups[k][i][j])
            row.append([groups[k][i][j], k // 8, k % 8])
        rows.append(row)
    highest = [
        [
            max((p for p, row in zip(RATES, rows, strict=True) if row[j][0] <= limit), default=None)
            for limit in LIMITS
        ]
        for j in (1, 3, 5)
    ]
    return dict(rows=len(allowed), bounds=rows, highest_ppm=highest)


def compute_layout(path, name, base, old, rotation):
    trace = hashlib.sha256()
    legacy = hashlib.sha256()
    table = hashlib.sha256()
    groups = []
    example = None
    with gzip.open(path, "rb") as f:
        for r in range(64):
            for s in range(8):
                cuts, plan = clock(r, s)
                parties, prior = [], []
                mask = np.searchsorted(cuts, np.arange(680), side="right") % 2
                for i in range(20):
                    truth = base[i] ^ mask
                    hold = base[(i + 10) % 20]
                    batch = read_family(f, trace)
                    person, sample = profile(batch, truth, hold, cuts)
                    parties.append(series(*person))
                    if example is None and r in rotation["common"] and sample is not None:
                        example = dict(row=r, shift=s, founder=i + 200, **sample)
                    clean, cost, harm, _ = events(batch, truth, hold, cuts, plan)
                    prior.append(all_rates(clean, cost, harm))
                rows = combine(parties)
                previous = joint(prior)
                for now, before in zip(rows, previous, strict=True):
                    legacy.update(struct.pack("<4Q", *before))
                    table.update(struct.pack("<6Q", *now))
                    for j in (0, 2):
                        demand(before[j] <= now[j] <= now[j + 1] <= before[j + 1], "containment")
                demand(rows[0] == [previous[0][0]] * 6, "clean path")
                groups.append(rows)
            print("Settled", name, r, flush=True)
        demand(not f.read(1), "extra records")
    demand(trace.hexdigest() == rotation["layouts"][name]["trace"], "archive")
    demand(legacy.hexdigest() == old["layouts"][name]["aggregate"], "raw ballot reference")
    return dict(
        aggregate=table.hexdigest(),
        anchor=groups[0],
        example=example,
        all=envelope(groups, range(512)),
        equal=envelope(groups, [i for i in range(512) if i // 8 % 9 == 0]),
        qualified=envelope(groups, [i for i in range(512) if i // 8 in rotation["common"]]),
    )


def compute(paths, reference, prior):
    sources()
    demand(digest(ROOT / "research/VERDICT_RISK_PROTOCOL.md") == DESIGN, "design")
    demand(digest(reference) == PARENT and digest(prior) == PREVIOUS, "reference summaries")
    rotation = json.loads(reference.read_bytes())
    old = json.loads(prior.read_bytes())
    _, x, _ = fixture()
    base = np.argmax(x[:, :, :2], axis=2)
    results = {
        key: compute_layout(path, key, base, old, rotation)
        for key, path in zip(LAYOUTS, paths, strict=True)
    }
    return dict(
        schema="tfcd.verdict-risk.v1",
        protocol=DESIGN,
        rotation=PARENT,
        ballot=PREVIOUS,
        scale=SCALE,
        limits=list(LIMITS),
        rates_ppm=list(RATES),
        columns=COLUMNS,
        layouts=results,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", type=Path, nargs=2)
    cli.add_argument("rotation", type=Path)
    cli.add_argument("ballot", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    write(args.output, compute(args.paths, args.rotation, args.ballot))
