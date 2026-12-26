"""Disjoint recipients and donors with a fixed-cost, delayed, binary feedback clock."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import hard_eval as hard
import numpy as np
from cohort_alarm_scores import WORLDS, population, switch
from fault_eval import demand, save
from live_context_eval import ROOT

from tfcd.artifacts import digest

PLAN = "eb78aa8e326cdc42694d48b7593395cfd0d56892c494bc7e0f2aaa8e9ae17e57"
PARENT = "9dd4540616afce3ae0cda5eb9647d64d3ad70bce4c7f20ad24b6214f10482042"
HAR = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
TRAIN = tuple(2027900101 + 100 * i for i in range(32))
TEST = tuple(2027920101 + 100 * i for i in range(64))
ADVICE = "SUG"
FIELDS = [
    "owner",
    "requested",
    "random",
    "local",
    "S",
    "U",
    "G",
    "state_S",
    "state_U",
    "state_G",
    "receipt",
]
WIDTH = 680 * len(FIELDS)


def cohorts(har):
    demand(
        digest(har) == HAR
        and digest(ROOT / "research/evidence/triad-route.json") == PARENT
        and digest(ROOT / "research/LEARNED_CORRECTION_PROTOCOL.md") == PLAN,
        "inputs",
    )
    train, test = population(har)
    people = sorted(set(train[2]))
    dev = np.isin(train[2], people[:9])
    sources = [tuple(a[dev] for a in train), tuple(a[~dev] for a in train), test]
    owners = [set(v[2]) for v in sources]
    demand(list(map(len, owners)) == [9, 12, 9] and len(set.union(*owners)) == 30, "people")
    return sources


def generator(key, stream):
    return np.random.default_rng([key, stream, 401])


def plan(key, phase):
    t = np.arange(680)
    pay = ((t < 64) | (t % 4 == phase)) & (t < 676)
    ids = np.flatnonzero((t < 676) & ~pay)
    pay[generator(key, 3).choice(ids, 31, replace=False)] = True
    demand(pay.sum() == 248, "budget")
    return pay


def local(x, asked, marked):
    # An answer at t sees labels through t-5. A stable distance tie favours the newer point.
    paid = np.flatnonzero(asked)
    end = np.searchsorted(paid, np.arange(680) - 4, side="left")
    pos = end[:, None] - 1 - np.arange(48)
    ids = paid[np.maximum(pos, 0)]
    d = np.sum((x[ids] - x[:, None]) ** 2, axis=-1)
    nearest = np.argsort(np.where(pos >= 0, d, np.inf), axis=1, kind="stable")[:, :5]
    ix = np.take_along_axis(ids, nearest, axis=1)
    n = marked[ix].sum(1)
    k = ((end >= 5) & (n >= 3)).astype(int)
    return k, (n == 2) | (n == 3), ids[:, :8]


def ridge(a, b, q):
    return hard.ridge_pred(hard.ridge_fit(a, b), q)


def episode(x, y, owners, advisors, ask, coin):
    # This tape stores a class only for paid items. The runner issues first, then reads its receipt.
    observed = np.where(ask, y, 0)
    k, weak, past = local(x, ask, observed)
    high = (k[past] != observed[past]).sum(1) >= 3
    private = ridge(x[:24], observed[:24], x)
    proposals = [advisors[0], ridge(x[24:48], observed[24:48], x), advisors[1]]
    cells = []
    for a in proposals:
        suspect = (a[past] != observed[past]).sum(1) >= 3
        c = 8 * weak + 4 * (private == a) + 2 * high + suspect
        cells.append(c)
    data = np.column_stack((owners, ask, coin, k, *proposals, *cells, np.where(ask, y, 2))).astype("u1")
    data[:64, 4:10] = 0
    return data


def group(sources, key, seq, dev):
    bank = sources[1]
    pool = sources[0 if dev else 2]
    donor, bits, _ = hard.draw_balanced(*bank[:2], generator(key, 1), 24)
    x, base, ids = hard.draw_balanced(*pool[:2], generator(key, 2))
    owners = pool[2][ids]
    ask = plan(key, seq % 4)
    coin = generator(key, 4).integers(2, size=680)
    cuts = (np.array([160, 300, 420, 560]) + generator(key, 5).integers(-20, 21, 4)).tolist()
    order = generator(key, 6).permutation(sorted(set(pool[2]))).tolist()
    advisors = [ridge(donor, bits, x), ridge(donor, generator(key, 7).permutation(bits), x)]
    for world in WORLDS:
        y = switch(owners, order, cuts, base, world)[0]
        yield episode(x, np.array(y), owners, advisors, ask, coin)


def fit(sources):
    totals = np.zeros((3, 16, 2), int)
    stamp = hashlib.sha256()
    for seq, key in enumerate(TRAIN):
        for tape in group(sources, key, seq, True):
            stamp.update(tape.tobytes())
            for a in range(3):
                idx = np.flatnonzero(
                    (tape[:, 1] == 1) & (tape[:, 3] != tape[:, 4 + a]) & (np.arange(680) >= 64)
                )
                for s in idx:
                    received = int(tape[s, -1] == tape[s, 3])
                    totals[a, tape[s, 7 + a]] += [1 - received, 1]
    return dict(
        schema="tfcd.learned-correction-prior.v1",
        protocol=PLAN,
        har=HAR,
        parent=PARENT,
        people=[sorted(map(int, set(s[2]))) for s in sources],
        seeds=list(TRAIN),
        counts=totals.tolist(),
        training=stamp.hexdigest(),
    )


def generate(sources, prior, out):
    expected = fit(sources)
    demand(expected == json.loads(prior.read_bytes()), "training receipts")
    out.mkdir()
    stamp = hashlib.sha256()
    file = out / "paid.gz"
    with file.open("xb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as handle:
        for seq, key in enumerate(TEST):
            for tape in group(sources, key, seq, False):
                stamp.update(tape.tobytes())
                handle.write(tape.tobytes())
    save(
        out / "paid.json",
        dict(
            schema="tfcd.learned-correction-tape.v1",
            protocol=PLAN,
            prior=digest(prior),
            seeds=list(TEST),
            fields=FIELDS,
            trace=stamp.hexdigest(),
            archive=digest(file),
        ),
    )


def read(folder, prior):
    source = folder / "paid.gz"
    header = json.loads((folder / "paid.json").read_bytes())
    with gzip.open(source, "rb") as f:
        b = f.read(256 * WIDTH + 1)
    demand(
        len(b) == 256 * WIDTH
        and header
        == dict(
            schema="tfcd.learned-correction-tape.v1",
            protocol=PLAN,
            prior=digest(prior),
            seeds=list(TEST),
            fields=FIELDS,
            trace=hashlib.sha256(b).hexdigest(),
            archive=digest(source),
        ),
        "records",
    )
    rows = np.frombuffer(b, "u1").reshape(256, 680, len(FIELDS))
    demand(
        np.all(rows[:, :, 1].sum(1) == 248) and np.array_equal(rows[:, :, -1] < 2, rows[:, :, 1] == 1),
        "receipts",
    )
    return rows, json.loads(prior.read_bytes())["counts"], header


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("folder", type=Path, nargs="?")
    a = p.parse_args()
    groups = cohorts(a.har)
    if a.folder is None:
        save(a.prior, fit(groups))
    else:
        generate(groups, a.prior, a.folder)
