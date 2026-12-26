"""Necessary conditions for recovery with the present clock and compulsory H24.

Nothing here chooses a prediction or changes a controller. The oracle gives
every non-mandatory answer, even an unknown one, full credit.
"""

import hashlib
from itertools import product

import numpy as np
from check_context_lock import check

from tfcd.artifacts import fixture

CUTS = (160, 300, 420, 560)


def request(i):
    # Rebuild the public schedule without reading the acquisition tool.
    base = {*range(64), *range(64 + i % 4, 676, 4)}
    pool = sorted(set(range(676)) - base)
    extra = np.random.default_rng([20200 + i, 3, 401]).choice(pool, 31, replace=False)
    indices = sorted(base.union(map(int, extra)))
    check(len(indices) == 248 and indices[-1] <= 675, "query schedule")
    return np.isin(np.arange(680), indices)


def mandatory(paid):
    # A receipt at the END of j+4 modifies a private copy at j+5.
    # The first observable publication is j+6, and j+8 is already too old.
    fresh = np.zeros(len(paid), bool)
    for j in np.flatnonzero(paid):
        fresh[j + 6 : j + 8] = True
    return ~fresh


def units(x):
    a, b, c, d = x.T
    return x * (1 / np.sqrt(a * a + b * b + c * c + d * d))[:, None]


def nearest(x, paid, lag, n):
    """Choose the same three physical ring positions, before looking at any labels."""
    t = np.minimum(np.arange(len(x)), 680)
    end = np.searchsorted(paid, t - lag)
    # Holdout sees all receipts at tick 680, even the last one.
    pos = end[:, None] - 1 - np.arange(n)
    row = np.arange(len(t))[:, None]
    pos = pos[row, np.argsort(pos % n, axis=1, kind="stable")]
    ids = paid[pos.clip(min=0)]
    u = units(x)
    dot = u[ids] * u[:, None, :]
    sim = dot[:, :, 0] + dot[:, :, 1] + dot[:, :, 2] + dot[:, :, 3]
    sim[(pos < 0) | (sim <= 0.7)] = 0.0
    best = np.argsort(-sim, axis=1, kind="stable")[:, :3]
    return ids[row, best], np.maximum(0.0, (sim[row, best] - 0.7) / 0.3)


def labels_for_all_actions(truth, ids, weights):
    # Enumerate all possible assignments to the two accumulators. Computing
    # one unsigned vote margin would miss rounding differences at exact ties.
    possible = []
    for actions in product(range(2), repeat=3):
        signed = np.where(truth[ids] == actions, weights, -weights)
        votes = np.zeros((len(ids), 2))
        for k, arm in enumerate(actions):
            votes[:, arm] += signed[:, k]
        possible.append(votes[:, 1] > votes[:, 0])
    return np.stack(possible, axis=1)


def lower_bound(errors):
    """Count disjoint compulsory mistakes needing repair, even for a perfect main model."""
    ends = np.arange(42, 63)
    starts = ends - 20
    windows = np.convolve(errors.astype(int), np.ones(20, dtype=int), mode="valid")
    # Every successful recovery sustained through step 62 must pass
    # both disjoint windows [22,42) and [42,62), among others.
    repairs = sum(max(0, int(windows[t]) - 1) for t in (22, 42))
    return [int(windows[:23].min()), int(windows[starts].max()), repairs]


def founders():
    _, x, y = fixture()
    cases = []
    identity = hashlib.sha256()
    for i in range(20):
        mask = request(i)
        missing = mandatory(mask)
        ids, weights = nearest(x[i], np.flatnonzero(mask), 4, 24)
        poss = labels_for_all_actions(y[i], ids, weights)
        forced = missing & (poss != y[i, :, None]).all(axis=1)
        identity.update(np.stack([mask, missing, forced, poss.min(1), poss.max(1)]).tobytes())
        series = [lower_bound(forced[s : s + 62]) for s in CUTS]
        cases.append(
            dict(
                i=i,
                uncertain=int((poss.min(1) != poss.max(1)).sum()),
                forced=int(missing.sum()),
                early=sum(int(missing[t : t + 42].sum()) for t in CUTS),
                lost=int(forced.sum()),
                windows=series,
                offsets=[np.flatnonzero(forced[s : s + 62]).tolist() for s in CUTS],
            )
        )
    panel = np.array([r["windows"] for r in cases]).reshape(80, 3)
    return dict(
        rows=cases,
        history=identity.hexdigest(),
        too_many_errors=int((panel[:, 0] > 1).sum()),
        min_errors=int(panel[:, 0].min()),
        histogram=np.bincount(panel[:, 0]).tolist(),
        at_least_repaired=int(panel[:, 2].sum()),
        mandatory_early=sum(r["early"] for r in cases),
        ambiguous=sum(r["uncertain"] for r in cases),
    )


def visibility():
    paid = near = covered = unavoidable = fast = flush = 0
    scale = 10**12
    for i in range(20):
        mask = request(i)
        ids = np.flatnonzero(mask)
        local = mandatory(mask)
        sparse = ids[ids >= 64]
        # Upper envelope: even unobserved conflicts are generously credited
        # to every requested answer, and uncertainty is always maximal.
        bound = 0
        for t in range(681):
            conflict = t >= 5 and mask[t - 5]
            if conflict and t >= 69 and 10 * bound >= 11 * scale:
                if t < 680:
                    fast += 1
                else:
                    flush += 1
            # Round outwards. The extra unit covers binary64 roundoff.
            bound = (3500 * bound + 65 * (259 if conflict else 96) * scale + 9999) // 10000 + 1
        paid += len(sparse)
        near += int((np.diff(ids)[-len(sparse) :] < 4).sum())
        covered += int((~local[sparse]).sum())
        unavoidable += int(local.sum())
    return dict(
        paid=paid,
        possible_recent=near,
        possible_fast=fast,
        possible_flush=flush,
        could_observe=covered,
        necessarily_local=paid - covered,
        forced_all=unavoidable,
    )
