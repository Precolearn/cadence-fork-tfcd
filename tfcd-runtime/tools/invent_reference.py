"""Scalar reference teacher, independent of the learner's composition interpreter."""

import itertools
import json
import statistics
from dataclasses import dataclass
from functools import lru_cache

import compare_eval as ce
import contrast_eval
import numpy as np
import trust_eval

from tfcd import invention as iv
from tfcd.challenges import exercises
from tfcd.comparisons import Pair, card
from tfcd.trace import ensure

NEW = 100
NAMES = tuple(f"{n}-{k}" for n in (25, 32) for k in ce.PLANTS)


def transform(z):
    midpoint = statistics.median_low(z)
    return (
        [abs(a) for a in z],
        [0 if not a else 1 if a > 0 else -1 for a in z],
        [z[i + 1] - z[i] for i in range(len(z) - 1)],
        [z[i + 2] - z[i] for i in range(len(z) - 2)],
        [sum(z[: i + 1]) for i in range(len(z))],
        [v - z[0] for v in z],
        [v - midpoint for v in z],
        list(reversed(z)),
    )


def measures(v):
    ordered = sorted(v)
    return (
        v[-1],
        min(v),
        max(v),
        max(v) - min(v),
        sum(v),
        statistics.median_low(v),
        len([a for a in v if a > 0]),
        1 + sum(a != b for a, b in itertools.pairwise(ordered)),
    )


@lru_cache(maxsize=768)
def expressions(x):
    seq = transform(x)
    views = [x, *seq]
    for v in seq:
        views.extend(transform(v))
    return np.array(
        ce.independent(x)[:64] + [val for y in views for z in measures(y) for val in (z, -z)],
        dtype=np.int64,
    )


def others(x):
    n = len(x)
    w = sorted(x)
    m = statistics.median_low(x)
    start = (n - 9) // 2
    half = n // 2
    delta = [b - a for a, b in itertools.pairwise(x)]
    integrated = list(itertools.accumulate(x))

    def dev(y):
        return max(abs((n - 1) * a - ((n - 1 - i) * y[0] + i * y[-1])) for i, a in enumerate(y))

    return [
        *ce.independent(x),
        w[3 * (n - 1) // 4] - w[(n - 1) // 4],
        x.index(w[-1]),
        max(i for i, v in enumerate(x) if v == w[0]),
        abs(sum(delta)),
        len([a for a in x if a > 0]),
        sum(map(abs, x)),
        x[0] + x[-1],
        sum(a * a for a in delta),
        m,
        len(set(x)),
        x.count(max(x)),
        sum(n * a > sum(x) for a in x),
        sum(a < b for a, b in itertools.pairwise(x)),
        n - 1 - delta.count(0),
        sum(x[i - 1] < x[i] > x[i + 1] for i in range(1, n - 1)),
        sum(a * b < 0 for a, b in itertools.pairwise(delta)),
        sum(x[n - 3 :]),
        sum(x[:3]),
        sum(x[start : start + 9]),
        sum(a * (-1) ** i for i, a in enumerate(x)),
        sum(abs(m - a) for a in x),
        n * sum(a * a for a in x) - sum(x) ** 2,
        sum(abs(x[i + 2] - x[i]) for i in range(n - 2)),
        dev(x),
        min(map(abs, delta)),
        max(sum(x[i : i + 4]) for i in range(n - 3)),
        abs(sum(x[:4]) - sum(x[-4:])),
        abs(x.index(max(x)) - x.index(min(x))),
        int(x[0] > 0) + sum(a <= 0 < b for a, b in itertools.pairwise(x)),
        dev(integrated),
        sum(map(abs, x[-half:])) - sum(map(abs, x[:half])),
        sum(abs(a - b) for a, b in itertools.pairwise(x) if a * b < 0),
    ]


@dataclass
class Matrix:
    scores: np.ndarray
    truth: np.ndarray
    pairs: object = None

    def targets(self, draw):
        return Matrix(self.scores, np.column_stack((self.truth, self.scores[:, draw])), self.pairs)

    def encode(self):
        return ce.pack(np.column_stack((self.scores, self.truth)).astype(np.uint8).tobytes())


def decode(blob, draw, key):
    n = {"32-tanks": 16, "28-tanks": 18}.get(key, 20)
    raw = np.frombuffer(ce.unpack(blob, n * (iv.SIZE + NEW)), dtype=np.uint8).reshape(n, -1)
    scores, truth = raw[:, : iv.SIZE], raw[:, iv.SIZE :]
    ensure(
        (raw <= 2).all()
        and np.array_equal(scores[:, ::2], np.choose(scores[:, 1::2], [0, 2, 1]))
        and np.array_equal(scores[:, :64], truth[:, :64]),
        "broken physical comparisons",
    )
    return Matrix(scores, truth).targets(draw)


def within(bits):
    return int.from_bytes(np.packbits(bits, bitorder="little").tobytes(), "little")


def matrix(pairs, full=True):
    if not pairs:
        raise ValueError("missing test pairs")
    scores = []
    truth = []
    for p in pairs:
        data = iv.counts(p)
        if full:
            a, b = expressions(p.left), expressions(p.right)
            votes = np.where(a == b, 0, np.where(a > b, 1, 2)).astype(np.uint8)
            ensure(tuple(within(votes == j) for j in range(3)) == data, "learner differs from reference")
        else:
            votes = np.unpackbits(
                np.frombuffer(
                    data[1].to_bytes(iv.SIZE // 8, "little") + data[2].to_bytes(iv.SIZE // 8, "little"),
                    dtype=np.uint8,
                ),
                bitorder="little",
            ).reshape(2, -1)
            votes = votes[0] + 2 * votes[1]
        scores.append(votes)
        truth.append(
            [
                1 if a > b else 2 if a < b else 0
                for a, b in zip(others(p.left), others(p.right), strict=True)
            ]
        )
    y = np.asarray(truth, dtype=np.uint8)
    ensure(y.shape == (len(pairs), NEW), "teacher shape")
    if len(pairs[0].left) == 25:
        ensure(
            np.array_equal(y[:, :92], contrast_eval.reference_table(pairs)), "different earlier labels"
        )
    return Matrix(np.vstack(scores), y, pairs)


def sample(scores, seed=817459, excluded=()):
    short = 64 + 16 * (1 + 8)
    seen = {row.tobytes() for row in scores[:, :short].T}
    seen.update(scores[:, i].tobytes() for i in excluded)
    targets = []
    for j in np.random.default_rng(seed).permutation(np.arange(short, iv.SIZE)):
        column = scores[:, j]
        if column.tobytes() in seen or min(np.count_nonzero(column == i) for i in (1, 2)) < 20:
            continue
        targets.append(int(j))
        seen.add(column.tobytes())
        if len(targets) == 16:
            return targets
    raise ValueError("not enough distinct comparison programs")


def banks(full, more=False):
    before = matrix(exercises(), full)
    draw = sample(before.scores)
    if more:
        draw.extend(sample(before.scores, 390177, draw))
    return draw, before.targets(draw), matrix(iv.questions(), full).targets(draw)


def recorded(folder, previous, more=False):
    dsads = folder / "dsads-uci.zip"
    ensure(ce.digest(dsads) == ce.SHA, "changed DSADS input")
    items = dict(ce.inputs(dsads, folder))

    ensure(json.loads(json.dumps(items["data"])) == previous["inputs"], "signals changed")
    result = {"25-" + k: matrix(items[k]) for k in ce.PLANTS}
    for k, (_, data) in trust_eval.datasets(folder).items():
        x = data[:, 1]
        n = 32 if k == "tanks" else 40
        starts = [i * (len(x) - 32) // (n - 1) for i in range(n)]
        ensure(min(np.diff(starts)) >= 32, "overlapping tests")
        parts = [card(np.rint(x[i : i + 32] * 1e6).astype(np.int64).tolist()) for i in starts]
        pairs = [Pair(a, b) for a, b in zip(parts[::2], parts[1::2], strict=True)]
        result["32-" + k] = matrix(pairs)
        if more:
            count = 36 if k == "tanks" else 40
            offsets = [j * (len(x) - 28) // (count - 1) for j in range(count)]
            ensure(min(np.diff(offsets)) >= 28, "overlapping follow-up tests")
            values = [card(np.rint(x[i : i + 28] * 1e6).astype(np.int64).tolist()) for i in offsets]
            result["28-" + k] = matrix(
                [Pair(a, b) for a, b in zip(values[::2], values[1::2], strict=True)]
            )
    return result
