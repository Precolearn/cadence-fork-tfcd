"""Measure coverage of disjoint input pairs and the limit of receipt-only evidence."""

import argparse
import hashlib
import json
from functools import lru_cache
from math import comb
from pathlib import Path

import hard_eval
import numpy as np
from fault_eval import demand
from validity_eval import ROOT
from window_identity_eval import parse

from tfcd.artifacts import digest, write

PLAN = "15a85c4f8eeb6b9c7d4fec2b1ef8e518434aecd746007f696d6a378d17461505"
PRIOR = "bcdb6247a804b6217cad8fc27bb3f9047a44886b3d9b6076e76381d5c75e15d2"
METHODS = ("bounded", "open", "uncorrected", "one_transition", "either")
LENGTH = 120


@lru_cache(maxsize=43)
def threshold(m):
    """Smallest true disagreement count at the specified one-look level."""
    demand(0 <= m <= 42, "pair count")
    mass = 0
    for j in range(m, -1, -1):
        mass += comb(m, j)
        if 3200 * mass > 2**m:
            return j + 1
    raise ValueError("tail")


def matching(distance, n, b):
    """Read only the observed rectangle. The greedy order also fixes all ties."""
    split = n - b
    demand(0 < split < n <= len(distance), "split")
    cross = distance[:split, split:n]
    order = np.argsort(cross, axis=None, kind="stable")
    used = set()
    pairs = []
    for v in order.tolist():
        i, j = divmod(v, b)
        j += split
        if i in used or j in used:
            continue
        pairs.append((i, j))
        used.update((i, j))
        if len(pairs) == min(split, b):
            break
    return np.asarray(pairs, dtype=int).T


def radius(distance):
    a, b = np.triu_indices(40, 1)
    d = np.sort(distance[a, b])
    return d[97] + (d[98] - d[97]) * (3.0 / 8)


def changed_distances(y):
    cuts = np.arange(40, min(77, len(y) - 43) + 1)
    signals = y[None, :] ^ (np.arange(len(y)) >= cuts[:, None])
    # Every single-transition reference is either 0*1* or its complement.
    out = []
    for k, row in zip(cuts, signals, strict=True):
        n = k + 42
        balance = np.r_[0, np.cumsum(row[:n], dtype=int) * 2 - np.arange(1, n + 1)]
        costs = balance + n - int(row[:n].sum())
        out.append(int(min(costs.min(), n - costs.max())))
    return out


def one_change(words):
    size = words.shape[-1]
    same = best = np.zeros((*words.shape[:-1], 2), np.int16)
    distances = np.empty(words.shape, np.int16)
    for j in range(size):
        bit = words[..., j]
        error = np.stack((bit, 1 - bit), axis=-1)
        best = error + np.minimum(best, same[..., ::-1])
        same = error + same
        distances[..., j] = best.min(-1)
    return distances


def clocks(points, truth):
    """No cut parameter. Last column denotes an unchanged prefix in every scenario."""
    length = len(points)
    demand(
        points.shape == (length, 4)
        and 41 <= length <= LENGTH
        and np.isfinite(points).all()
        and np.max(np.abs(points)) < 128,
        "features",
    )
    demand(truth.ndim == 2 and truth.shape[-1] == length and np.isin(truth, [0, 1]).all(), "answers")
    truth = truth.astype("u1")
    distance = np.sum((points[:, None, :] - points) ** 2, axis=-1)
    limit = radius(distance)
    hits = np.full((len(METHODS), len(truth), length + 1), length, np.uint8)
    support = np.zeros(length, np.uint8)
    corrupt = truth[:, None, :] ^ np.eye(length + 1, length, dtype=np.uint8)[None, :, :]
    steps = one_change(corrupt)
    for n in range(41, length):
        hits[3][(hits[3] == length) & (steps[..., n - 1] > 1)] = n
        for b in (28, 42):
            if n <= b:
                continue
            i, j = matching(distance, n, b)
            keep = int((distance[i, j] <= limit).sum())
            support[n] = max(int(support[n]), keep)
            for bounded in (False, True):
                m = keep if bounded else len(i)
                cutoff = threshold(m)
                if cutoff > m:
                    continue
                p, q = i[:m], j[:m]
                bad = truth[:, p] ^ truth[:, q]
                votes = np.broadcast_to(bad.sum(1, dtype=int)[:, None], hits.shape[1:]).copy()
                for pos in (p, q):
                    votes[:, pos] += 1 - 2 * bad.astype(int)
                for mode in (0, 2) if bounded else (1,):
                    penalty = int(mode != 2)
                    hits[mode][(hits[mode] == length) & (votes >= cutoff + penalty)] = n
    hits[4] = np.minimum(hits[0], hits[3])
    return hits, support


def record(q, y, cut, ordered, book):
    length = len(y)
    demand(length == LENGTH and 40 <= cut <= 77, "length and cut")
    flip = y.copy()
    flip[cut:] ^= 1
    truth = np.stack((y, flip))
    hits, support = clocks(q, truth)
    book.update(
        q.astype("<f8").tobytes() + truth.astype("u1").tobytes() + hits.tobytes() + support.tobytes()
    )
    changes = np.flatnonzero(y[:-1] != y[1:]) + 1
    distance = int(one_change(truth)[1, cut + 41])
    row = [cut, len(changes), int(support[cut + 1 : cut + 43].max()), distance, int(cut in changes)]
    for fixed, change in hits:
        row.extend(map(int, (fixed[-1], fixed[cut], fixed.min(), change[-1], change.min(), change.max())))
    extra = changed_distances(y) if ordered else []
    if ordered:
        demand(distance == extra[cut - 40], "deadline distance")
        row.extend(
            [
                extra.count(0),
                extra.count(1),
                extra.count(2),
                sum(d >= 3 for d in extra),
                sum(40 <= i <= 77 for i in changes),
            ]
        )
        book.update(bytes(extra))
    if len(changes) <= 1:
        demand(
            hits[3, 0].min() == length and (hits[3, 1].max() <= cut + 42) == (distance >= 3), "separation"
        )
    return list(map(int, row))


def report(rows, ordered):
    a = np.asarray(rows, dtype=int)
    cut, changes, peak, gap, aligned = a[:, :5].T
    info = dict(
        stable=int((changes == 0).sum()),
        single=int((changes == 1).sum()),
        multiple=int((changes > 1).sum()),
        support13=int((peak >= 13).sum()),
        support14=int((peak >= 14).sum()),
        # Post-hoc diagnostics for the first feasible tail with one and two lost disagreements.
        support16=int((peak >= 16).sum()),
        support20=int((peak >= 20).sum()),
        aligned=int(aligned.sum()),
        distances=np.bincount(np.minimum(gap, 3), minlength=4).tolist(),
        all_cuts=a[:, -5:].sum(0).tolist() if ordered else [],
    )
    scores = {}
    for pos, name in enumerate(METHODS):
        fixed, fault, possible, change, early, late = a[:, 5 + pos * 6 : 11 + pos * 6].T
        robust = (early > cut) & (late <= cut + 42)
        near = (peak >= 16) if not pos else np.ones_like(robust)
        scores[name] = dict(
            fixed=int((fixed < LENGTH).sum()),
            fault=int((fault < LENGTH).sum()),
            possible_false=int((possible < LENGTH).sum()),
            timely=int(((change > cut) & (change <= cut + 42)).sum()),
            always_timely=int(robust.sum()),
            premature=int((early <= cut).sum()),
            delays=[int((robust & (late <= cut + j)).sum()) for j in (14, 28, 35, 42)],
            both=int(((possible == LENGTH) & robust).sum()),
        )
        demand(np.all(~robust | near), "unreachable without support")
    return dict(rows=rows, distribution=info, scores=scores)


def score(wisdm):
    parent = ROOT / "research/evidence/tree-alarm.json"
    demand(
        digest(ROOT / "research/PAIR_SUPPORT_PROTOCOL.md") == PLAN and digest(parent) == PRIOR, "protocol"
    )
    source = json.loads(parent.read_bytes())["trace"]["selection"]["wisdm"]
    demand(digest(wisdm) == source, "WISDM")
    book = hashlib.sha256()
    panels = {}
    passed = True
    for tag, ((x, y, user, take), _) in parse(wisdm).items():
        panels[tag] = {}
        for label, people in (("review", range(1600, 1630)), ("pilot", range(1630, 1651))):
            scale = (user >= 1630 if label == "review" else user < 1630) & take
            _, q, *_ = hard_eval.zscore(x[scale], x)
            groups = {"original": [], "shuffled": []}
            for who in people:
                ids = np.flatnonzero((user == who) & take)[:LENGTH]
                demand(len(ids) == LENGTH, "unexpected short recording")
                k = (
                    int(np.random.default_rng([25123219, who]).integers(40, 78))
                    if label == "review"
                    else 59
                )
                shuffled = np.random.default_rng([25122931, who]).permutation(ids)
                for form, idx in (("original", ids), ("shuffled", shuffled)):
                    groups[form].append(record(q[idx], y[idx].astype("u1"), k, form == "original", book))
            panels[tag][label] = {
                form: report(records, form == "original") for form, records in groups.items()
            }
            result = panels[tag][label]["original"]["scores"]["bounded"]
            if label == "review":
                passed &= result["possible_false"] <= 1 and result["always_timely"] >= 29
            print(tag, label, result, flush=True)
    demand(set(panels) == {"watch", "phone"}, "devices")
    return dict(
        schema="tfcd.pair-support.v1",
        protocol=PLAN,
        prior=PRIOR,
        wisdm=source,
        clocks=book.hexdigest(),
        panels=panels,
        passed=passed,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wisdm", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    demand(not args.output.exists(), "destination")
    write(args.output, score(args.wisdm))
