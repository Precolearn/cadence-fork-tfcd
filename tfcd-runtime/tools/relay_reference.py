"""Held-out dynamics and full relabeling enumeration. Deliberately omit the probe planner."""

from itertools import permutations

import numpy as np

from tfcd.trace import ensure


def hidden(rig):
    kind, at, buttons, labels = rig._toy.pack()
    # Independently tabulate all outputs. Rows use visible names, not the internal positions.
    rows = [None] * 32
    for x in range(8):
        for j, k in enumerate(buttons):
            if rig.design == "drum":
                y = (x + [1, 7, 3, 4][k]) % 8
            elif kind == "dial":
                order = [7, 1, 2, 6] if rig.design == "elbow" and not x else [1, 7, 2, 6]
                y = (x + order[k]) % 8
            elif kind == "lights":
                y = x ^ (1, 2, 4, 7)[k]
            else:
                ensure(kind == "tank", "unknown machine")
                y = (min(7, x + 2), x - int(x > 0), 2 * x if x < 4 else 7, x >> 1)[k]
            rows[4 * labels[x] + j] = labels[y]
    ensure(rig.sense() == labels[at], "wrong origin")
    return tuple(rows)


def verify(calls, start, truth):
    position = start
    measured = {}
    for origin, key, how, forecast, seen in calls:
        ensure(origin == position and truth[4 * origin + key] == seen, "false observation")
        i = 4 * origin + key
        ensure((i in measured) == (how == "observed"), "source confusion")
        if i in measured:
            ensure(forecast == seen, "prior fact changed")
        elif how == "open":
            ensure(forecast is None, "prediction not filed")
        else:
            ensure(how == "inferred" and forecast in range(8), "undeclared estimate")
        measured[i] = seen
        position = seen
    return position, tuple(measured.get(i) for i in range(32))


def exhaustive(b):
    # Enumerate all complete assignments, pruning only after computing observed equalities.
    labels = np.asarray(list(permutations(range(8))), dtype=np.int16)
    totals = np.zeros((32, 8), dtype=np.int64)
    families = set()
    for n, source in enumerate(b.bank):
        direct = np.asarray(source, dtype=np.int16)
        for knobs in permutations(range(4)):
            keep = labels
            for i, y in enumerate(b.evidence):
                if y is not None:
                    keep = keep[direct[4 * keep[:, i // 4] + knobs[i % 4]] == keep[:, y]]
                    if not len(keep):
                        break
            if not len(keep):
                continue
            families.add(n)
            inverse = np.argsort(keep, axis=1)
            for i in range(32):
                v = direct[4 * keep[:, i // 4] + knobs[i % 4]]
                predicted = inverse[np.arange(len(keep)), v]
                totals[i] += np.bincount(predicted, minlength=8)
    ensure(
        b.families == tuple(sorted(families)) and all(totals.sum(axis=1) == b.count),
        "different assignment count",
    )
    for i, row in enumerate(totals):
        ensure(tuple(np.flatnonzero(row)) == b.options(i), "different transferred action")
        if i // 4 not in b.missing:
            ensure(b.gain(i) == (b.count - int(row.max()), b.count), "different worst branch")
    return totals.tolist()
