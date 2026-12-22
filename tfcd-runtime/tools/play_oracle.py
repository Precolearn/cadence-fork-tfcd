"""Exhaustively index observed strings, then combine them independently of the explorer."""

from itertools import product

from motif_reference import shape

from tfcd.play import Path
from tfcd.play_space import INSTRUMENTS, Device
from tfcd.trace import ensure


def truth(kind, x, k):
    if kind == "dial":
        return (x + [1, 7, 2, 6][k]) % 8
    if kind == "lights":
        return (x ^ 2**k) if k != 3 else 7 - x
    if kind == "tank":
        if k == 0:
            return min(7, x + 2)
        if k == 1:
            return x - int(x > 0)
        if k == 2:
            return 2 * x if x < 4 else 7
        return x >> 1
    raise ValueError("unknown environment")


def edges(device):
    kind, _, keys, display = device.pack()
    return [display[truth(kind, display.index(v), k)] for v in range(8) for k in keys]


def follow(table, start, keys):
    here = start
    path = [start]
    for i in keys:
        here = table[4 * here + i]
        path.append(here)
    return tuple(path)


def shortest(table, avoid):
    # Walks to the staging point may revisit equivalent labels, so use all-pairs relaxation.
    vertices = [x for x in range(8) if x != avoid]
    routes = {(v, v): () for v in vertices}

    def save(x, y, keys):
        old = routes.get((x, y))
        if old is None or (len(keys), keys) < (len(old), old):
            routes[x, y] = keys

    for u in vertices:
        for k in range(4):
            end = table[4 * u + k]
            if end != avoid:
                save(u, end, (k,))
    for v in vertices:
        for x, y in product(vertices, repeat=2):
            if (x, v) in routes and (v, y) in routes:
                save(x, y, routes[x, v] + routes[v, y])
    return routes


class Enumeration:
    def __init__(self, kind):
        ensure(kind in INSTRUMENTS, "unknown environment")
        toy = Device(kind, 0, tuple(range(4)), tuple(range(8)))
        self.table = edges(toy)
        self.stage = {v: shortest(self.table, v) for v in (None, *range(8))}
        self.paths = {}
        self.strings = 0
        for u in range(8):
            for length in range(2, 7):
                for keys in product(range(4), repeat=length):
                    self.strings += 1
                    seen = follow(self.table, u, keys)
                    if any(x == seen[j + 1] for j, x in enumerate(seen[:-1])):
                        continue
                    name = shape(seen)
                    for v in (None, *range(8)):
                        if v not in seen:
                            # product iterates in lexicographic order; equal endpoints are substitutable.
                            options = self.paths.setdefault((u, v, name), {})
                            options.setdefault(seen[-1], keys)

    def lookup(self, here, goal):
        start = self.stage[goal.avoid]
        answers = []
        for origin in range(8):
            if (here, origin) not in start:
                continue
            base = start[here, origin]
            for end, initial in self.paths.get((origin, goal.avoid, goal.words[0]), {}).items():
                if len(goal.words) == 1:
                    answers.append(base + initial)
                else:
                    for last in self.paths.get((end, goal.avoid, goal.words[1]), {}).values():
                        answers.append(base + initial + last)
        if not answers:
            return None
        best = min(answers, key=lambda k: (len(k), k))
        return Path(best, follow(self.table, here, best))
