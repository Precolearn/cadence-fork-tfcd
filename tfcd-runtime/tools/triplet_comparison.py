"""Repeat the weak-label comparison using Algorithm 1 (Mazzetto et al., 2023), including line 10."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from check_quorum import bits, uniforms
from fault_eval import demand, save

from tfcd.artifacts import digest, fixture

ROOT = Path(__file__).resolve().parents[1]
PLAN = "05d75ffc7a9bcdad9feaa1056eb79c6534fdec7496d7d2736750a14b9b3d96d2"


def algorithm(opinions, maximum, adaptive):
    """Only R is scored. With three labelers, the remaining pair is unique."""
    m = maximum.bit_length()
    scale = math.sqrt(2 * math.log((2 * m - 1) * 6 / 0.05))
    products = opinions * np.roll(opinions, -1, axis=-1)
    widths = np.ones(products.shape[:2], int)
    chosen = products.astype(float)
    for r in (2, 4, 8, 16, 32):
        if r > maximum:
            break
        new = np.lib.stride_tricks.sliding_window_view(products, r, axis=1).mean(axis=-1)
        if not adaptive and r == maximum:
            chosen = new
            widths = np.full(new.shape[:2], r)
            break
        tail = np.s_[:, r - 1 :]
        eligible = widths[tail] == r // 2
        bound = scale * (0.1 + math.sqrt(0.5)) / math.sqrt(r // 2)
        upgrade = eligible & (np.max(np.abs(new - chosen[tail]), axis=2) <= bound)
        widths[tail][upgrade] = r
        chosen[tail][upgrade] = new[upgrade]
    ra, ab, br = np.moveaxis(chosen, 2, 0)
    ratio = np.divide(ra * br, ab, out=np.zeros_like(ab), where=ab != 0)
    estimate = (1 + np.sqrt(np.abs(ratio))) / 2
    return widths, estimate < 0.90, ab == 0, estimate > 1


def integer_check(opinions, maximum, adaptive):
    # Independent prefix sums of the three pairwise agreements, with exact integer cutoffs.
    channels = opinions.transpose(2, 0, 1)
    sums = np.stack(
        [
            np.cumsum(np.where(channels[i] == channels[j], 1, -1), axis=1)
            for i, j in ((0, 1), (0, 2), (1, 2))
        ]
    )
    sums = np.pad(sums, ((0, 0), (0, 0), (1, 0)))

    def window(r):
        return sums[:, :, r:] - sums[:, :, :-r]

    if not adaptive:
        a, b, c = window(maximum)
        width = np.full_like(a, maximum)
    else:
        old = window(1)
        width = np.ones_like(old[0])
        size = 1
        while size < maximum:
            larger = window(2 * size)
            offset = 2 * size - 1
            differences = np.abs(larger - 2 * old[:, :, offset:]).max(axis=0)
            limit = (
                8 * size * math.log((2 * maximum.bit_length() - 1) * 120) * (0.1 + 1 / math.sqrt(2)) ** 2
            )
            take = (width[:, offset:] == size) & (differences**2 <= limit)
            old[:, :, offset:] = np.where(take, larger, old[:, :, offset:])
            width[:, offset:] += size * take
            size *= 2
        a, b, c = old
    denom = width * np.abs(c)
    numer = np.abs(a * b)
    return width, (denom == 0) | (25 * numer < 16 * denom), denom == 0, (denom != 0) & (numer > denom)


def timings(ticks, flags):
    first = np.min(np.where(flags, ticks, 680), axis=1)
    return dict(
        early=int((first < 160).sum()),
        by16=int(((first >= 160) & (first < 176)).sum()),
        by32=int(((first >= 160) & (first < 192)).sum()),
        after32=int(((first >= 192) & (first < 680)).sum()),
        never=int((first == 680).sum()),
    )


def compare(ticks, opinions, previous):
    result = {}
    for size in (16, 32):
        for adaptive in (False, True):
            output = algorithm(opinions, size, adaptive)
            reference = integer_check(opinions, size, adaptive)
            for a, b in zip(output, reference, strict=True):
                demand(np.array_equal(a, b), "triplet reconstruction")
            width, fired, missing, above = output
            t = ticks if adaptive else ticks[:, size - 1 :]
            if not adaptive:
                old = timings(t, fired & ~missing)
                old.update(unavailable=int(missing.sum()), out_of_range=int(above.sum()))
                demand(old == previous[f"triplet{size}"], "prior fixed estimates changed")
            sizes, counts = np.unique(width, return_counts=True)
            result[("adaptive" if adaptive else "fixed") + str(size)] = dict(
                **timings(t, fired),
                zero=int(missing.sum()),
                out_of_range=int(above.sum()),
                windows={str(w): int(n) for w, n in zip(sizes, counts, strict=True)},
            )
    return result


def evaluate(folder):
    plan = ROOT / "research/TRIPLET_PROTOCOL.md"
    demand(digest(plan) == PLAN, "plan")
    q = json.loads((folder / "quorum.json").read_bytes())
    path = folder / "events.jsonl"
    demand(
        digest(path) == q["trace"]
        and digest(folder / "quorum.json") == digest(ROOT / "research/evidence/quorum.json"),
        "ledger",
    )
    _, x, _ = fixture()
    target = (x[:, :, 1] > x[:, :, 0]).astype(int)
    target[:, 160:300] ^= 1
    target[:, 420:560] ^= 1
    groups = {}
    with path.open() as f:
        for r in map(json.loads, f):
            if "stride" not in r:
                continue
            i = r["i"]
            t = np.flatnonzero(bits(r, "queries"))
            _, u = uniforms(25122509, r["rep"], i)
            correct = (bits(r, "actions")[t] == target[i, t]).astype(int)
            groups.setdefault(f"{r['stride']}/{r['mode']}", []).append(
                (t, bits(r, "reports")[t], correct, u[t, :2])
            )
    cells = {}
    for group, rows in groups.items():
        demand(len(rows) == 420, "short group")
        ticks, reported, good, errors = map(np.stack, zip(*rows, strict=True))
        for pct, common in ((1, False), (1, True), (5, False), (5, True), (40, False)):
            key = f"{group}/{pct}" + ("-common" if common else "")
            a = good ^ (errors[:, :, 0] < pct / 100)
            b = a if common else good ^ (errors[:, :, 1] < pct / 100)
            opinions = (2 * np.stack([reported, a, b], axis=2) - 1).astype(np.int8)
            cells[key] = compare(ticks, opinions, q["monitors"][key])
    demand(set(cells) == set(q["monitors"]) and digest(plan) == PLAN, "missing groups")
    save(folder / "triplet.json", dict(protocol=PLAN, trace=q["trace"], cells=cells))
    print("Two calculations agree on every window in", len(cells), "settings")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    evaluate(cli.parse_args().folder)
