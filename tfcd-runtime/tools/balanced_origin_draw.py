"""Paired HAR streams with label- and person-matched reserves, held outside each stream."""

import numpy as np
from fault_eval import demand

BASE = 2027021501
SOURCES = "UDE"


def groups(data, fold):
    a, r = divmod(fold, 7)
    demand(0 <= a < 2, "fold")
    panel = np.unique(data[0][2]).reshape(3, 7)

    def pick(order):
        return [int(panel[i, (r + t + a * i) % 7]) for t in order for i in range(3)]

    u, d = pick([0, 1, 3]), pick([2, 4, 5])
    e = np.unique(data[1][2]).tolist()
    demand(len(set(u + d + e)) == 27, "pool overlap")
    return dict(U=u, D=d, E=e)


def quota(j, k, c):
    return 1 + int((j + k) % 9 // 3 == c)


def blocks(ix, width):
    # Partition contiguous runs, keeping one unused neighbour on both sides.
    for run in np.split(ix, np.flatnonzero(np.diff(ix) != 1) + 1):
        for pos in range(0, len(run) - width + 1, width):
            yield run[pos : pos + width]


def draw(data, fold, k):
    demand(0 <= k < 9, "replicate")
    pools = groups(data, fold)
    start = BASE + 9 * fold + k
    chunks = [[] for _ in range(4)]
    samples = {}
    for source, owners in pools.items():
        rows = []
        _, y, who = data[int(source == "E")]
        for j, person in enumerate(owners):
            for c in (0, 1):
                ix = np.flatnonzero((who == person) & (y == c))
                rng = np.random.default_rng([BASE, fold, person, c])
                options = list(blocks(ix, 4))
                demand(len(options) >= 9, "insufficient reserves")
                reserve = options[rng.permutation(len(options))[k]]
                n = quota(j, k, c)
                rows.extend(reserve[1 : 1 + n])
                if source != "U":
                    continue
                # Two separately balanced prefixes, 2 per class for qualification.
                old = quota(j, k + 3, c)
                size = old + n + 2
                use = np.setdiff1d(ix, reserve)
                fit = list(blocks(use, size + 2))
                demand(len(fit) > 0, "short prefix")
                rand = np.random.default_rng([start, person, c, 431])
                row = fit[rand.integers(len(fit))]
                q = rand.permutation(row[1:-1])
                rest = rand.permutation(np.setdiff1d(use, row))
                total = 33 + int((j + k) % 9 == 3 * ((c + 1) % 3))
                demand(len(rest) >= total, "short score")
                for part, a in zip(
                    chunks, (q[:old], q[old : old + n], q[old + n :], rest[:total]), strict=True
                ):
                    part.extend(a)
        samples[source] = np.asarray(rows, dtype=int)
    cuts = np.array([160, 300, 420, 560]) + np.random.default_rng([start, 97]).integers(-20, 21, 4)
    perm = np.random.default_rng([start, 329])
    stream = np.concatenate([perm.permutation(v) for v in chunks])
    demand([len(v) for v in chunks] == [24, 24, 36, 596] and len(set(stream)) == 680, "stream shape")
    demand(not set(stream) & set(samples["U"]), "source leakage")
    return stream, samples, cuts.tolist()
