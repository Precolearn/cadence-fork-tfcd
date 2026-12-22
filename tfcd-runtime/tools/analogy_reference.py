"""Independent records of local equality, with direct Fraction probability checks."""

import math
from collections import defaultdict
from fractions import Fraction
from itertools import permutations

import numpy as np

from tfcd.analogy import MASS, TOTAL, WEIGHT, Analogy, Bank
from tfcd.trace import ensure


def layout(items):
    return tuple(items.index(x) for x in items)


def add(table, tail, y):
    for n in range(2, min(6, len(tail)) + 1):
        past = tail[-n:]
        data = table[layout(past)]
        outcome = past.index(y) if y in past else n
        data[outcome] += 1
        if sum(data) > 127:
            data[:] = [m // 2 for m in data]


def rebuild(events):
    table = defaultdict(lambda: [0] * 7)
    tail = []
    for _, y, first in events:
        if first:
            tail = []
        add(table, tail, y)
        tail = [*tail[-5:], y]
    return table


def check_permutations(events):
    # A full equality matrix is a sufficient statistic for both the row and the updated slot.
    # Check every actual source contribution for each of the 40,320 bijections.
    windows = defaultdict(list)
    tape = []
    for _, y, first in events:
        if first:
            tape = []
        tape = (*tape[-6:], y)
        for k in range(3, len(tape) + 1):
            windows[k].append(tape[-k:])
    relabel = np.array(list(permutations(range(8))), dtype=np.uint8)
    for k, rows in windows.items():
        matrix = np.array(rows, dtype=np.uint8)
        i, j = np.triu_indices(k, 1)
        equality = matrix[:, i] == matrix[:, j]
        for a in range(0, len(relabel), 128):
            variant = relabel[a : a + 128, matrix]
            ensure(
                (equality[None, :, :] == (variant[:, :, i] == variant[:, :, j])).all(), "changed equality"
            )
    return dict(renamings=len(relabel), windows=sum(map(len, windows.values())))


def allocated(weights):
    d = sum(weights)
    raw = [Fraction((TOTAL - 7) * w, d) for w in weights]
    r = [math.floor(p) + int(p > 0) for p in raw]
    for i in sorted(range(8), key=lambda j: (math.floor(raw[j]) - raw[j], j))[: TOTAL - sum(r)]:
        r[i] += 1
    return tuple(r)


def forecast(plain, history, table, source):
    p = plain
    for n in range(2, min(6, len(history)) + 1):
        prev = history[-n:]
        key = layout(prev)
        home = table.get(key, [0] * 7)
        loan = source.get(key, [0] * 7)
        if not any(home) and not any(loan):
            continue

        def rate(row, y, prev=prev, n=n):
            return row[prev.index(y)] if y in prev else Fraction(row[n], 8 - len(set(prev)))

        masses = [
            Fraction(8 * m, TOTAL) + rate(home, y) + Fraction(8, sum(loan) + 8) * rate(loan, y)
            for y, m in enumerate(p)
        ]
        p = allocated(masses)
    return p


class Other:
    def __init__(self, source, shuffled):
        self.real = rebuild(source)
        self.shuffle = rebuild(shuffled)
        self.bank = defaultdict(lambda: [0] * 7)
        self.tail = []
        self.checked = 0

    def check(self, analog, views, g, h, ordinal):
        if ordinal >= 10 and ordinal % 257:
            return
        base, c, t, guard, randomized, alt = views
        f = analog.predict()
        ensure(tuple(self.tail) == f.tail and g == f.gate, "wrong depth or gate")
        ensure(forecast(base, self.tail, self.bank, {}) == c, "different cold probabilities")
        ensure(forecast(base, self.tail, self.bank, self.real) == t, "different structural probabilities")
        ensure(
            forecast(base, self.tail, self.bank, self.shuffle) == randomized,
            "different shuffled probabilities",
        )
        for weight, prior, provided in ((g, t, guard), (h, randomized, alt)):
            result = [
                Fraction(weight * v + (WEIGHT - weight) * w, MASS) for v, w in zip(prior, c, strict=True)
            ]
            ensure(
                all(Fraction(n, MASS) == x for n, x in zip(provided, result, strict=True)),
                "different gate",
            )
        restored = Analogy.read(analog.pack())
        ensure(restored.predict() == f and restored.pack() == analog.pack(), "restarted differently")
        self.checked += 1

    def push(self, y, fresh):
        if fresh:
            self.tail = []
        add(self.bank, self.tail, y)
        self.tail = [*self.tail[-5:], y]


def check_gate(g, c, t, m, after):
    ensure(
        0 < after < WEIGHT
        and m > 0
        and ((WEIGHT - 2) * g * t <= after * m)
        and (WEIGHT - 2) * (WEIGHT - g) * c <= (WEIGHT - after) * m,
        "branch dropped",
    )
    ensure(after == 1 + math.floor((WEIGHT - 2) * Fraction(g * t, m)), "different rounding")


def direct(events):
    counts = Bank()
    tail = ()
    for _, y, begin in events:
        if begin:
            tail = ()
        counts.add(tail, y)
        tail = (*tail[-5:], y)
    return counts
