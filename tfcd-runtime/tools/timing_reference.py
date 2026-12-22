"""Independent timing check using runs, dense integer columns and individual risk ticks.

This module does not import the forecast, debounce or learning implementation.
The full series is retained by the retrospective checker only. At forecast i,
all training slices end strictly before row i.
"""

from bisect import bisect_right
from itertools import groupby, islice
from typing import NamedTuple

import numpy as np

from tfcd.trace import ensure

EDGES = (2, 3, 4, 8, 16, 32, 64, 128)
ONE = 4096


class Row(NamedTuple):
    at: int
    key: tuple
    stop: int
    hit: bool


def sections(codes):
    chunk = []
    for tick, x in enumerate(codes, 1):
        if x & 24:
            if chunk:
                yield chunk
            chunk = []
        if x & 8 == 0:
            chunk.append((tick, x & 7))
    if chunk:
        yield chunk


def rows(codes):
    output = []
    for chunk in sections(codes):
        onsets = []
        for mask, run in groupby(chunk, lambda x: x[1]):
            pair = list(islice(run, 2))
            if len(pair) == 2 and (not onsets or onsets[-1][1] != mask):
                onsets.append((pair[1][0], mask))
        for j, (when, mask) in enumerate(onsets):
            key = (
                mask,
                onsets[j - 1][1] if j else 8,
                onsets[j - 2][1] if j > 1 else 8,
                when - onsets[j - 1][0] if j else 0,
            )
            terminal = j + 1 < len(onsets)
            finish = onsets[j + 1][0] if terminal else chunk[-1][0]
            output.append(Row(when, key, finish - when, terminal))
    return output


def flags(key):
    now, old, earlier, d = key
    a, b, c = [now // k % 2 for k in (1, 2, 4)]
    flips = [old != 8 and now // k % 2 != old // k % 2 for k in (1, 2, 4)]
    return [
        a,
        b,
        c,
        a + b + c >= 2,
        now == 7,
        now == 0,
        *flips,
        now == earlier,
        1 < d < 5,
        d > 15,
        old == 8,
    ]


def outcomes(r):
    detail = [bisect_right(EDGES, n) - 1 for n in range(2, r.stop + 1)]
    risk = np.bincount(detail, minlength=8).tolist()
    hit = [0] * 8
    if r.hit:
        hit[detail[-1]] = 1
    return risk + hit


def mix(stats, prior=None):
    n, k = stats[:8], stats[8:]
    if prior is None:
        a, b = divmod((1 + int(k.sum())) * ONE, 16 + int(n.sum()))
        prior = min(ONE - 1, max(1, a + int(b * 2 >= 16 + n.sum())))
    quot, rem = np.divmod(k * ONE + prior * 12, n + 12)
    return np.clip(quot + (2 * rem >= n + 12), 1, 4095)


def cost(stats, prob):
    return int(stats[:8] @ (prob * prob) + stats[8:] @ (ONE * (ONE - 2 * prob)))


def split(outcomes, columns, index, check, parent=None, depth=0):
    if depth == 3 or len(index) < 16 or len(check) < 4:
        return None
    full = outcomes[index].sum(axis=0)
    baseline = mix(full, parent)
    current = cost(full, baseline)
    choices = []
    for f in range(13):
        yes = columns[index, f]
        if len(yes) < 8 + yes.sum() or yes.sum() < 8:
            continue
        positive = outcomes[index[yes]].sum(axis=0)
        negative = full - positive
        if min(positive[8:].sum(), negative[8:].sum()) < 4:
            continue
        py = mix(positive, baseline)
        pn = mix(negative, baseline)
        residual = cost(positive, py) + cost(negative, pn)
        if residual < current:
            choices.append((residual, f, pn, py))
    if not choices:
        return None
    residual, f, pn, py = min(choices, key=lambda s: s[:2])
    condition = columns[:, f]
    va = check[~condition[check]]
    vb = check[condition[check]]
    if len(va) < 2 or len(vb) < 2:
        return None
    a = outcomes[va].sum(axis=0)
    b = outcomes[vb].sum(axis=0)
    benefit = cost(a + b, baseline) - cost(a, pn) - cost(b, py)
    if benefit <= 0:
        return None
    return (
        f,
        current - residual,
        benefit,
        len(check),
        split(outcomes, columns, index[~condition[index]], va, baseline, depth + 1),
        split(outcomes, columns, index[condition[index]], vb, baseline, depth + 1),
    )


class Mirror:
    def __init__(self, parts):
        self.events = [r for x in parts for r in x]
        self.tests = np.asarray([flags(r.key) for r in self.events], dtype=bool).reshape(-1, 13)
        self.cells = np.asarray([outcomes(r) for r in self.events], dtype=np.int64).reshape(-1, 16)
        self.masks = np.asarray([r.key[0] for r in self.events])
        self.shape = None
        self.index = 0

    def check(self, entry, tick, tree, predict, models):
        i = self.index
        record = self.events[i]
        ensure(
            record.at == tick
            and record.key == entry.cue
            and record.stop == entry.length
            and record.hit == entry.changed,
            "independent run boundary",
        )
        ensure(self.shape == tree, "tree before episode")
        active = np.arange(max(0, i - 256), i)
        observed = self.cells[active].sum(axis=0)
        uniform, x = divmod((int(observed[8:].sum()) + 1) * ONE, int(observed[:8].sum()) + 16)
        rate = min(4095, max(1, uniform + int(x * 2 >= observed[:8].sum() + 16)))
        base = mix(observed, rate)
        these = active[self.masks[active] == record.key[0]]
        exact = self.cells[these].sum(axis=0)
        use = base
        branch = self.shape
        path = []
        local = observed
        while branch is not None:
            field = branch[0]
            gate = bool(self.tests[i, field])
            active = active[self.tests[active, field] == gate]
            if not len(active):
                break
            path.append((field, gate))
            local = self.cells[active].sum(axis=0)
            use = mix(local, use)
            branch = branch[4 + int(gate)]
        expected = np.vstack((np.full(8, rate), base, mix(exact, base), use, mix(exact, use)))
        ensure(
            np.array_equal(models, expected)
            and tuple(path) == predict.path
            and record.key == predict.cue,
            "independent prediction",
        )
        for counts, flat in [(predict.counts, observed), (predict.local, local), (predict.exact, exact)]:
            ensure(np.array_equal(counts.risk + counts.hits, flat), "incorrect sample support")
        self.index += 1
        if self.index % 16 == 0 and self.index >= 32:
            window = np.arange(max(0, self.index - 256), self.index)
            pivot = len(window) * 3 // 4
            self.shape = split(self.cells, self.tests, window[:pivot], window[pivot:])
        return expected.tolist()


class Score:
    """One bin per tenth of predicted probability. No binning of labels."""

    def __init__(self):
        self.hits = self.n = self.rows = 0
        self.errors = [0] * 5
        self.bins = [[[0, 0, 0, 0] for _ in range(10)] for _ in range(5)]

    def expand(self, r, values):
        self.rows += 1
        self.hits += int(r.changed)
        for k in range(2, r.length + 1):
            self.n += 1
            b = bisect_right(EDGES, k) - 1
            result = int(r.changed and k == r.length)
            for j, model in enumerate(values):
                p = model[b]
                loss = (p - ONE * result) ** 2
                self.errors[j] += loss
                v = self.bins[j][10 * p // ONE]
                v[0] += 1
                v[1] += p
                v[2] += result
                v[3] += loss

    def pack(self):
        return dict(rows=self.rows, hits=self.hits, n=self.n, loss=self.errors, bins=self.bins)
