"""Offline answers from raw state codes and enumerated walks, outside the live learner."""

from itertools import permutations, product

import numpy as np
from motif_reference import shape

from tfcd.trace import ensure

SIGNS = {"交替": "ABABAB", "三拍": "ABC", "回轉": "ABAC", "短波": "ABAB"}


def cases():
    counts = ("", "兩次", "三次")
    operators = ("接", "之前先")
    for a in SIGNS:
        for n, r in enumerate(counts, 1):
            yield a + r, (SIGNS[a],) * n
    for a, b in permutations(SIGNS, 2):
        for i, j in product(range(3), repeat=2):
            x, y = (SIGNS[a],) * (i + 1), (SIGNS[b],) * (j + 1)
            for m in operators:
                yield a + counts[i] + m + b + counts[j], x + y if m == "接" else y + x
    for a, b, c in permutations(SIGNS, 3):
        seq = (SIGNS[a], SIGNS[b], SIGNS[c])
        yield a + "接" + b + "接" + c, seq
        yield a + "之前先" + b + "之前先" + c, seq[::-1]
    for a, b, c in permutations(SIGNS, 3):
        yield a + "接" + b + "之前先" + c, ()
        yield a + "之前先" + b + "接" + c, ()


def decode(raw):
    # At least two consecutive equal values after a gap, ignoring runs of the current state.
    prev = stable = None
    for i, v in enumerate(raw, 1):
        if v >= 16 or v % 16 == 8:
            stable = prev = None
        if v % 16 == 8:
            continue
        item = v % 16
        if item == prev and item != stable:
            yield i, item, stable is None
            stable = item
        prev = item


class History:
    def __init__(self, raw, examples):
        self.events = list(decode(raw))
        self.words = {}
        self.exact = {}
        n = len(self.events)
        for w in SIGNS.values():
            a = np.zeros(n, dtype=bool)
            b = np.zeros(n, dtype=bool)
            for i in range(n - len(w) + 1):
                rows = self.events[i : i + len(w)]
                if any(t[2] for t in rows[1:]):
                    continue
                window = tuple(k[1] for k in rows)
                a[i] = shape(window) == w
                b[i] = window == examples[w]
            self.words[w] = a
            self.exact[w] = b

    def find(self, words, *, fixed=False):
        width = 1 + sum(len(w) - 1 for w in words)
        n = max(0, len(self.events) - width + 1)
        matches = np.ones(n, dtype=bool)
        offset = 0
        masks = self.exact if fixed else self.words
        for w in words:
            matches &= masks[w][offset : offset + n]
            offset += len(w) - 1
        return np.flatnonzero(matches).tolist()

    def verify(self, idx, words):
        start = self.find(words)
        count = idx.locate(words)
        width = 1 + sum(len(w) - 1 for w in words)
        end = len(self.events)
        separate = 0
        for i in reversed(start):
            if i + width <= end:
                separate += 1
                end = i
        ensure(
            len(start) == count.total
            and separate == count.separate
            and [(i, i + width) for i in start] == list(idx.instances(words)),
            "different memory search",
        )
        for hit, i in ((count.first, start[:1]), (count.last, start[-1:])):
            if not i:
                ensure(hit is None, "false occurrence")
                continue
            rows = self.events[i[0] : i[0] + width]
            ensure(
                tuple(hit) == (rows[0][0], rows[-1][0], tuple(r[1] for r in rows)), "different position"
            )
        exact = self.find(words, fixed=True)
        ensure(set(exact) <= set(start), "literal match outside search")
        return [start, len(exact), separate]


def remember(d, key, seq):
    if key not in d or (len(seq), seq) < (len(d[key]), d[key]):
        d[key] = seq


class Walks:
    def __init__(self, table, here):
        self.here = here
        self.paths = {}
        self.origins = {}
        self.table = table
        for avoid in (None, *range(8)):
            allowed = [j for j in range(8) if j != avoid]
            routes = {(i, i): () for i in allowed}
            for x, key in product(allowed, range(4)):
                y = table[4 * x + key]
                if y in allowed:
                    remember(routes, (x, y), (key,))
            for z in allowed:
                for x, y in product(allowed, repeat=2):
                    if (x, z) in routes and (z, y) in routes:
                        remember(routes, (x, y), routes[x, z] + routes[z, y])
            self.origins[avoid] = {v: r for (u, v), r in routes.items() if u == here}
        wanted = set(SIGNS.values())
        for x in range(8):
            for steps in sorted({len(w) - 1 for w in wanted}):
                for moves in product(range(4), repeat=steps):
                    v = [x]
                    for k in moves:
                        u = table[4 * v[-1] + k]
                        if u is None or u == v[-1]:
                            break
                        v.append(u)
                    else:
                        name = shape(v)
                        if name in wanted:
                            for a in (None, *range(8)):
                                if a not in v:
                                    self.paths.setdefault((a, name), {}).setdefault((x, v[-1]), moves)

    def lookup(self, words, avoid):
        best = {k: () for k in range(8)}
        for w in reversed(words):
            prev = {}
            for (u, v), keys in self.paths.get((avoid, w), {}).items():
                if v in best:
                    remember(prev, u, keys + best[v])
            best = prev
        options = [prefix + best[v] for v, prefix in self.origins[avoid].items() if v in best]
        return min(options, key=lambda item: (len(item), item), default=None)
