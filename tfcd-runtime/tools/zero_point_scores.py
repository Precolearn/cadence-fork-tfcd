"""Compare observed short-memory support and waiting at the last affordable loss."""

import argparse
import gzip
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from disagreement_route_eval import ALL, WIDTH
from disagreement_route_scores import BANDS, WORLDS
from fault_eval import demand, save
from zero_point_eval import NEW, PARENT, PLAN, PRIOR, TIMING, validate

from tfcd.artifacts import digest

NAMES = (
    "short",
    "two",
    "wide",
    "both",
    "only",
    "against",
    "all_short",
    "short_alone",
    "order",
    "half",
    "wait",
    "reset4",
    "first4",
    "reset2",
)
FIELDS = ("gain", "floor", "issued", "zero", "won", "exhausted")
SEEDS = ALL + NEW


def condition(name, h, w, order, half):
    if name == "wide":
        return w
    if name == "both":
        return h and w
    if name == "only":
        return h and not w
    if name == "against":
        return not h
    if name == "order":
        return order
    if name == "half":
        return half
    return h if name in ("short", "all_short", "short_alone") else True


def play(items, name):
    demand(name in NAMES, "unknown policy")
    reset = name in ("reset4", "reset2")
    high = name in ("reset4", "first4")
    active = False
    capital = used = offers = wins = waiting = vote = low = 0
    mask = bytearray()
    for v, h, w, other, later in items:
        want = active or name == "short_alone"
        take = want and capital >= 0
        if take and capital == 0:
            waiting += 1
            take = waiting % 2 == 0 if name == "wait" else condition(name, h, w, other, later)
        if name in ("all_short", "short_alone"):
            take = take and h
        mask.append(int(want) + 2 * int(take))
        before = capital
        if take:
            used += 1
            if not capital:
                offers += 1
                wins += v == 1
            capital += v
            low = min(low, capital)
        vote = max(0, vote + (-v if active else v))
        if vote >= (4 if high and not active else 2):
            active = not active
            high = False
            vote = 0
        if reset and before > 0 and not capital:
            active = False
            high = name == "reset4"
            vote = 0
    demand(low >= -1 and int(capital < 0) == offers - wins, "one-loss guarantee")
    return mask, [capital, low, used, offers, wins, int(capital < 0)]


def diagnose(items, plan):
    table = [[0, 0] for _ in range(7)]
    peak = balance = 0
    for j, ((v, h, w, _, _), chosen) in enumerate(zip(items, plan, strict=True)):
        if chosen & 1:
            cell = 2 * h + w
            table[cell][0] += 1
            table[cell][1] += v == 1
        balance = max(0, balance + v)
        if peak < balance and balance in (2, 4, 6) and j + 1 < len(items):
            table[3 + balance // 2] = [1, int(items[j + 1][0] == 1)]
        peak = max(peak, balance)
    return table


def one(row, other, stamp):
    a, k, b, h, y = row
    where = np.flatnonzero(a != k)
    support = a == h
    gain = np.where(a[where] == y[where], 1, -1)
    items = list(
        zip(
            gain.tolist(),
            support[where].tolist(),
            (a[where] == b[where]).tolist(),
            other[where].tolist(),
            support[(where + 310) % 620].tolist(),
            strict=True,
        )
    )
    stamp.update(struct.pack("<H", len(items)))
    scores = []
    table = None
    for name in NAMES:
        bits, values = play(items, name)
        stamp.update(bits)
        stamp.update(struct.pack("<6h", *values))
        scores.append(values)
        if name == "two":
            table = diagnose(items, bits)
    return scores, table


def panel(values, table, starts, prior):
    gains = values[:, :, :, 0]
    group = gains.sum(1)
    totals = {}
    for j, name in enumerate(NAMES):
        minimum = int(group[:, j].argmin())
        fields = values[:, :, j, 2:].sum((0, 1)).tolist()
        totals[name] = [
            int(group[:, j].sum()),
            int(group[minimum, j]),
            starts[minimum],
            int((group[:, j] < 0).sum()),
            int(values[:, :, j, 1].min()),
            *fields,
        ]
    if prior is not None:
        demand(group[:, 1].tolist() == [r[4] for r in prior["groups"]], "two gains")
    lead = totals["short"]
    main = group[:, 0]
    two = group[:, 1]
    paired = gains[:, :, 0] - gains[:, :, 1]
    return dict(
        totals=totals,
        groups=group.tolist(),
        signals=table.sum((0, 1)).tolist(),
        changes=[int(((main >= 0) & (two < 0)).sum()), int(((main < 0) & (two >= 0)).sum())],
        paired=[int((paired > 0).sum()), int((paired == 0).sum()), int((paired < 0).sum())],
        floor=lead[1] >= 0 and lead[4] >= -1,
        value=all(lead[0] > totals[x][0] for x in ("two", "order", "half", "wait")),
    )


def parts(raw, stamp, starts, prior):
    data = np.unpackbits(np.frombuffer(raw, "u1"), bitorder="little").reshape(len(starts), 20, 2, 5, 680)[
        ..., 60:
    ]
    result = {}
    for w, key in enumerate(WORLDS):
        base = data[:, :, w]
        support = base[:, :, 0] == base[:, :, 3]
        rows = [
            one(base[j, i], support[(j + 1) % len(starts), i], stamp)
            for j in range(len(starts))
            for i in range(20)
        ]
        values, table = zip(*rows, strict=True)
        result[key] = panel(
            np.asarray(values).reshape(len(starts), 20, len(NAMES), 6),
            np.asarray(table).reshape(len(starts), 20, 7, 2),
            starts,
            prior[key] if prior else None,
        )
    return result


def score(previous, folder):
    validate()
    parent = json.loads(PRIOR.read_bytes())
    info = json.loads((folder / "groups.json").read_bytes())
    reference = parent["tape"]
    expected = dict(
        reference,
        schema="tfcd.zero-point-inputs.v1",
        protocol=PLAN,
        starts=list(NEW),
        orders=info["orders"],
        archive=info["archive"],
        trace=info["trace"],
    )
    demand(info == expected, "new metadata")
    stamp = hashlib.sha256()
    panels = {}
    for directory, metadata, spans in [
        (previous, reference, BANDS),
        (folder, info, (("held", 1032, 1544),)),
    ]:
        archive = directory / "proposals.gz"
        demand(
            digest(archive) == metadata["archive"]
            and json.loads((directory / "groups.json").read_bytes()) == metadata,
            "archive",
        )
        trace = hashlib.sha256()
        with gzip.open(archive, "rb") as f:
            for name, start, stop in spans:
                size = (stop - start) * WIDTH
                raw = f.read(size)
                demand(len(raw) == size, "missing offers")
                trace.update(raw)
                panels[name] = parts(raw, stamp, SEEDS[start:stop], parent["panels"].get(name))
                print(name, flush=True)
            demand(not f.read(1) and trace.hexdigest() == metadata["trace"], "coverage")
    return dict(
        schema="tfcd.zero-point.v1",
        protocol=PLAN,
        parent=PARENT,
        timing=TIMING,
        tape=info,
        trace=stamp.hexdigest(),
        order=list(NAMES),
        totals=["net", "minimum", "first", "losses", *FIELDS[1:]],
        signals=["neither", "wide", "short", "both", "threshold2", "threshold4", "threshold6"],
        panels=panels,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    save(a.output, score(a.previous, a.folder))
