"""Forward-only tests of whether a person's winning readout persists."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from live_context_eval import DRAWS_ALL, LIMITS, ROOT

from tfcd.artifacts import digest

PLAN = "eee503eb746e7e2e5b5e813f596301ae7e51f8c48c93b7cffb9a820c6dbfbd71"
PARENT = "77e4e7e6ca6516964e589ff208917e69923d35cdb4ccb17ba7d56ff147ae3c16"
ROSTER = (1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30)
CUT = 310
COUNTS = ["net", "raw", "borrow", "first", "first_loss", "down", "nonlocal", "training"]
BASE = ["own", "three", "pair", "pooled"]


def rotate(labels, shift):
    """A fake owner has the same number of exposures in each ten-row block."""
    return np.roll(labels.reshape(-1, 10), -shift, axis=1).ravel()


def history(owners, gains, n):
    result = np.zeros((n, gains.shape[1]), dtype=np.int64)
    np.add.at(result, owners, gains)
    return result


def choose(scores, margin=1):
    head = scores.argmax(axis=1)
    return np.where(scores.max(axis=1) >= margin, head, 0)


def candidates(owners, gains, n):
    scores = history(owners, gains, n)
    own = choose(scores)
    choices = [
        own,
        choose(scores, 3),
        choose(scores[:, :2]),
        np.repeat(choose(scores.sum(axis=0, keepdims=True)), n),
    ]
    choices.extend(np.roll(own, -i) for i in range(1, n))
    for shift in range(1, 10):
        choices.append(choose(history(rotate(owners, shift), gains, n)))
    return scores, np.stack(choices)


def possible(owners, gains, n):
    """A clairvoyant constant head can survive a visit at -1 if the next result is a win."""
    total = 0
    for i in range(n):
        path = gains[owners == i].cumsum(axis=0)
        if path.size:
            legal = path.min(axis=0) >= -1
            total += int(path[-1, legal].max())
    return total


def apply(owners, gains, choices, train, mark):
    # At lag one a stream can only stop on hitting -1. No future value is
    # used in the eligibility mask. A zero means agreement, not a payment.
    n = choices.shape[1]
    proposed = gains[np.arange(len(owners)), choices[:, owners]]
    used = np.zeros_like(proposed)
    first = np.zeros((len(choices), n), dtype=int)
    down = first.copy()
    for i in range(n):
        rows = owners == i
        x = proposed[:, rows]
        if not x.size:
            continue
        stopped = np.minimum.accumulate(x.cumsum(axis=1), axis=1) < 0
        active = np.ones_like(x, dtype=bool)
        active[:, 1:] = ~stopped[:, :-1]
        used[:, rows] = x * active
        first[:, i] = x[np.arange(len(x)), (x != 0).argmax(axis=1)]
        down[:, i] = stopped[:, -1]
    demand(used.shape == proposed.shape, "actions")
    mark.update(choices.astype("u1").tobytes())
    mark.update((used + 1).astype("u1").tobytes())
    values = [
        used.sum(1),
        proposed.sum(1),
        np.count_nonzero(used, axis=1),
        np.count_nonzero(first, axis=1),
        (first < 0).sum(1),
        down.sum(1),
        np.count_nonzero(choices, axis=1),
        train[np.arange(n), choices].sum(1),
    ]
    return np.stack(values, axis=1)


def analyze(row, arm, mark):
    path = row["paths"][arm]
    cols = [path["home"], path["default"], *path["banks"]]

    def bits(s):
        return np.frombuffer(s.encode("ascii"), dtype="u1")[60:]

    truth = bits(row["truth"])
    hits = np.stack([bits(col) == truth for col in cols], axis=1).astype("i1")
    gains = hits - hits[:, :1]
    owners = np.array([ROSTER.index(v) for v in row["owners"][60:]])
    n = len(ROSTER)
    demand(len(owners) == len(truth) == 2 * CUT and hits.shape[1] == LIMITS[arm] + 2, "extent")
    train, choices = candidates(owners[:CUT], gains[:CUT], n)
    spent = apply(owners[CUT:], gains[CUT:], choices, train, mark)
    bounds = [possible(rotate(owners, s), gains, n) for s in range(10)]
    suffix = possible(owners[CUT:], gains[CUT:], n)
    h = hits[:, 0]
    k = bits(row["knn"]) == truth
    counts = [h[:CUT].sum(), k[:CUT].sum(), h[CUT:].sum(), k[CUT:].sum(), suffix, *bounds]
    return np.array(counts), spent


def accept(home, knn, net):
    own, _, _, pool = net[:4]
    return bool(
        home + own >= knn
        and own >= max(0, pool)
        and 20 * own > sum(net[4:24])
        and 9 * own > sum(net[24:])
    )


def summarize(items, ref):
    hist, stats = map(np.stack, zip(*items, strict=True))
    pre, k0, home, knn, late, *bounds = hist.sum(0).tolist()
    demand(
        pre + home == ref["home"]
        and k0 + knn == ref["knn"]
        and pre + home + bounds[0] == ref["ceilings"][12],
        "prior ceiling",
    )
    data = stats.sum(0).tolist()
    net = [row[0] for row in data]
    pairs = np.column_stack(
        (hist[:, :6], stats[:, 0, 0], stats[:, 3, 0], stats[:, 4:24, 0].sum(1), stats[:, 24:, 0].sum(1))
    )
    return dict(
        before=[pre, k0],
        home=home,
        knn=knn,
        late=late,
        oracle=bounds,
        tests=data,
        pairs=pairs.tolist(),
        passed=accept(home, knn, net),
    )


def score(folder):
    parent = ROOT / "research/evidence/live-context.json"
    data = folder / "live.gz"
    demand(
        digest(ROOT / "research/PERSON_MATCH_PROTOCOL.md") == PLAN and digest(parent) == PARENT,
        "pinned inputs",
    )
    ref = json.loads(parent.read_bytes())
    demand(
        json.loads((folder / "live.json").read_bytes()) == ref["trace"]
        and digest(data) == ref["trace"]["ledger"],
        "paths",
    )
    cells = {}
    with gzip.open(data, "rt") as stream:
        for track in DRAWS_ALL:
            for world in ("reversing", "fixed"):
                label = track + "/" + world
                mark = hashlib.sha256()
                entries = {key: [] for key in LIMITS}
                for i in range(20):
                    row = json.loads(next(stream))
                    demand((row["track"], row["world"], row["index"]) == (track, world, i), "order")
                    for arm in LIMITS:
                        entries[arm].append(analyze(row, arm, mark))
                cells[label] = dict(
                    trace=mark.hexdigest(),
                    arms={
                        k: summarize(items, ref["cells"][label]["arms"][k])
                        for k, items in entries.items()
                    },
                )
                print(label, cells[label]["arms"]["native"]["tests"][0], flush=True)
        demand(not stream.read(), "unexpected row")
    return dict(
        schema="tfcd.person-match.v1",
        protocol=PLAN,
        parent=PARENT,
        cells=cells,
        fields=COUNTS,
        methods=BASE + [f"other{i}" for i in range(1, 21)] + [f"block{i}" for i in range(1, 10)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    save(a.output, score(a.folder))
