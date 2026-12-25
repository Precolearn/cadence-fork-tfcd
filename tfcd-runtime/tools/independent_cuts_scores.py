"""Score every retained path, accounting for reviews even on paths proven equivalent."""

import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np
from fault_eval import demand
from independent_cuts_eval import BASE, COUNT, DESIGN, PHASES, flips, positions
from review_window_eval import history
from rotation_scores import first

from tfcd.artifacts import digest, fixture, write

PARENT = "12160f7534a8048248de217af6d46cee26112469fd08d00226c2ad76f3b6f9e3"
FIELDS = [
    "first",
    "extra",
    "exposed",
    "clean_late",
    "late",
    "hold",
    "either",
    "latest_by_42",
    "peak",
    "largest_drop",
]


def read(stream, h, count):
    raw = stream.read(255 * count)
    demand(len(raw) == 255 * count, "incomplete records")
    h.update(raw)
    return np.unpackbits(
        np.frombuffer(raw, dtype="u1").reshape(-1, 3, 85), bitorder="little", axis=2
    ).astype(bool)


def select(clean, truth):
    sites = np.flatnonzero(clean[1])
    demand(len(sites) >= 85, "too few checks")
    ok = clean[0, sites] == truth[sites]
    recent = history(ok) <= 3
    return sites, ~ok | recent, ~ok & ~recent


def account(asked, right, sites, review, missed):
    clean = len(sites) + int(review.sum())
    prices = clean + 2 - review.astype(int)
    times = sites[missed]
    demand(len(asked) == len(times) + 1, "incorrect number of exposed branches")
    for j, k in enumerate(np.flatnonzero(missed), 1):
        t = sites[k]
        active = asked[j]
        demand(active[t] and not right[j, t], "invalid exposure")
        reply = right[j].copy()
        reply[t] = True
        checked = reply[active]
        prices[k] = len(checked) + int((~checked | (history(checked) <= 3)).sum())
    peak = max(int(prices.max()), clean + int(review.any()))
    return peak, prices.astype("<u2").tobytes()


def score(batch, truth, reference, cuts, sites, review, missed):
    a, q, hold = batch.transpose(1, 0, 2)
    right = a == truth
    peak, prices = account(q, right, sites, review, missed)
    hit = first(right, cuts)
    kept = (hold == reference).sum(axis=1)
    late = np.any((hit[1:] == 0) & (hit[0] != 0), axis=1)
    drops = kept[0] - kept
    below = drops[1:] > 0
    clean = int((hit[0] == 0).sum())
    stat = [
        len(sites),
        int(review.sum()),
        len(q) - 1,
        clean,
        int(late.sum()),
        int(below.sum()),
        int((late | below).sum()),
        int(hit.max()),
        peak,
        int(drops.max()),
    ]
    examples = {}
    for kind, which in (("clean", np.array([clean])), ("late", late), ("hold", below)):
        if which.any():
            j = 0 if kind == "clean" else int(which.argmax()) + 1
            examples[kind] = dict(
                time=int(sites[missed][j - 1]) if j else None,
                prior=hit[0].tolist(),
                observed=hit[j].tolist(),
                held=[int(kept[0]), int(kept[j])],
            )
    return stat, prices, examples


def aggregate(table, axis):
    out = table.sum(axis=axis)
    out[..., 7:] = table[..., 7:].max(axis=axis)
    return out


def phase_result(table, examples):
    rows = aggregate(table, 0)
    late = rows[:, 3] > 0
    harmed = rows[:, 6] > 0
    over = 4 * rows[:, 1] > rows[:, 0]
    passed = ~(late | harmed | over)
    return dict(
        passed=int(passed.sum()),
        mask=np.packbits(passed, bitorder="little").tobytes().hex(),
        counts=dict(clean=int(late.sum()), hurt=int(harmed.sum()), budget=int(over.sum())),
        totals=aggregate(rows, 0).tolist(),
        founders=aggregate(table, 1).tolist(),
        examples=examples,
        table=hashlib.sha256(table.astype("<u2").tobytes()).hexdigest(),
    )


def layout(path, base):
    cuts = positions()
    changes = flips(cuts)
    h, costs = hashlib.sha256(), hashlib.sha256()
    summaries = {}
    with gzip.open(path, "rb") as f:
        for phase in PHASES:
            table = np.zeros((20, COUNT, len(FIELDS)), dtype=int)
            examples = {}
            for i in range(20):
                for n, switch in enumerate(cuts):
                    truth = base[i] ^ changes[n]
                    clean = read(f, h, 1)
                    sites, guards, misses = select(clean[0], truth)
                    extra = read(f, h, int(misses.sum()))
                    batch = np.concatenate((clean, extra))
                    values, bills, found = score(
                        batch, truth, base[(i + 10) % 20], switch, sites, guards, misses
                    )
                    table[i, n] = values
                    costs.update(bills)
                    for label, example in found.items():
                        examples.setdefault(
                            label, dict(founder=200 + i, case=n, cuts=switch.tolist(), **example)
                        )
                print("Scored", path.name, phase, i + 200, flush=True)
            summaries[str(phase)] = phase_result(table, examples)
        demand(not f.read(1), "trailing branch")
    return dict(trace=h.hexdigest(), costs=costs.hexdigest(), phases=summaries)


def compare(paths):
    demand(digest(BASE / "INDEPENDENT_CUTS_PROTOCOL.md") == DESIGN, "protocol")
    _, x, _ = fixture()
    base = np.argmax(x[:, :, :2], axis=2).astype("u1")
    records = {key: layout(p, base) for key, p in zip(("native", "dual64"), paths, strict=True)}
    common = {}
    for phase in PHASES:
        masks = [int(row["phases"][str(phase)]["mask"], 16) for row in records.values()]
        common[str(phase)] = (masks[0] & masks[1]).bit_count()
    return dict(
        schema="tfcd.independent-cuts.v1",
        protocol=DESIGN,
        rotation=PARENT,
        fields=FIELDS,
        layouts=records,
        common=common,
        passed=common["0"] == COUNT,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ledgers", type=Path, nargs=2)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    write(args.output, compare(args.ledgers))
