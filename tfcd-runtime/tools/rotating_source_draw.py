"""Rotate nine-person recipients and two independent suppliers through all 30 HAR identities."""

from collections import Counter

import numpy as np
from balanced_origin_draw import blocks, quota
from fault_eval import demand

BASE = 2027040101
ORIGINAL = (0, 3, 4, 8, 11, 12, 16, 22, 23)
BASES = (
    ("0022111023", "0201201132", "1322010102"),
    ("3211002120", "2013210210", "0122213100"),
    ("2010231210", "1100031222", "0120213012"),
)


def seating(train, test):
    demand(len(set(train)) == 21 and len(set(test)) == 9 and len(set(train) | set(test)) == 30, "cohorts")
    people = iter(sorted(set(map(int, train))))
    external = iter(sorted(set(map(int, test))))
    return [next(external) if index in ORIGINAL else next(people) for index in range(30)]


def roles(people, fold):
    batch, shift = divmod(fold, 10)
    demand(len(people) == len(set(people)) == 30 and 0 <= batch < 3, "panel")
    cells = [[] for _ in range(4)]
    for i, person in enumerate(people):
        col, row = divmod(i, 3)
        desk = int(BASES[batch][row][(col - shift) % 10])
        cells[desk].append(person)
    demand(list(map(len, cells)) == [9, 9, 9, 3], "role size")
    return cells


def panel(people):
    table = [roles(people, fold) for fold in range(30)]
    for start in (0, 10, 20):
        for p in people:
            counts = [sum(p in row[t] for row in table[start : start + 10]) for t in range(4)]
            demand(counts == [3, 3, 3, 1], "unbalanced")
    original = {people[j] for j in ORIGINAL}
    counts = Counter(len(original.intersection(z)) for row in table for z in row[:3])
    edges = Counter(
        (r, s, p, q)
        for row in table
        for r in range(3)
        for s in range(3)
        if s != r
        for p in row[r]
        for q in row[s]
    )
    demand(len(edges) == 5220 and min(counts) == 1 and max(counts) == 4, "coverage")
    return table, sorted(Counter(edges.values()).items()), sorted(counts.items())


def sample(data, roles, fold, k):
    demand(0 <= fold < 30 and 0 <= k < 9, "index")
    _, y, who = data
    key = BASE + 9 * fold + k
    parts = [[], [], [], []]
    offers = {}
    for kind, owners in zip("UDE", roles[:3], strict=True):
        supplied = []
        for slot, p in enumerate(owners):
            for c in range(2):
                ids = np.flatnonzero((who == p) & (y == c))
                options = list(blocks(ids, 4))
                demand(len(options) >= 9, "reserve")
                rng = np.random.default_rng([BASE, fold, p, c])
                box = options[rng.permutation(len(options))[k]]
                n = quota(slot, k, c)
                supplied.extend(box[1 : 1 + n])
                if kind != "U":
                    continue
                old = quota(slot, k + 3, c)
                pool = np.setdiff1d(ids, box)
                fits = list(blocks(pool, n + old + 4))
                demand(fits, "prefix")
                step = np.random.default_rng([key, p, c, 431])
                fit = fits[step.integers(len(fits))]
                prefix = step.permutation(fit[1:-1])
                tail = step.permutation(np.setdiff1d(pool, fit))
                want = 33 + int((slot + k) % 9 == 3 + 3 * c)
                demand(len(tail) >= want, "score")
                for out, chunk in zip(
                    parts, (prefix[:old], prefix[old : old + n], prefix[-2:], tail[:want]), strict=True
                ):
                    out.extend(chunk)
        offers[kind] = np.asarray(supplied, dtype=int)
    shuffle = np.random.default_rng([key, 329])
    stream = np.concatenate([shuffle.permutation(ids) for ids in parts])
    demand(list(map(len, parts)) == [24, 24, 36, 596] and len(set(stream)) == 680, "stream")
    jumps = np.random.default_rng([key, 97]).integers(-20, 21, 4)
    return stream, offers, (jumps + np.array([160, 300, 420, 560])).tolist()
