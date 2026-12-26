"""Replay per-person choices by completing every unresolved five-bit truth table."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from functools import cache
from pathlib import Path

from check_validity import ROOT, require, sha

RADII = (0, 1, 2, 4, 8, 12, 16, 20, 24, 32)
NAMES = (
    "local",
    "default",
    "knn48",
    "wait20",
    "once16",
    "rolling",
    *map(str, RADII),
    "unbounded",
    "batch",
    "personal",
    "leaders",
)


def people(block, model):
    for index, item in enumerate(block):
        path = item["paths"][model]
        opts = {i: b for i, b in enumerate(path["banks"])}
        opts[-1] = item["refs"]["recent24"]
        require(opts[-1] == path["reads"]["local"], "fallback")
        # Sort by explicit priority, independent of the storage index of D.
        order = sorted(opts, key=lambda i: (i != path["end"], i))
        for owner in sorted(set(item["person"])):
            take = [j for j in range(680) if item["person"][j] == owner]

            def compact(source, take=take):
                return sum(int(source[i]) << z for z, i in enumerate(take))

            yield (
                index,
                owner,
                len(take),
                compact(item["truth"]),
                [compact(opts[i]) for i in order],
                compact(item["refs"]["knn48"]),
            )


@cache
def losing(selected, credit):
    return tuple(
        x for x in range(32) if credit + (selected & x).bit_count() - (selected & ~x).bit_count() < 0
    )


def min_needed(errors, forecasts):
    # Truth bit one means H lost. Complete even the undecided warm-up slots.
    price = [1000] * 32
    for before, pattern in zip(errors, forecasts, strict=True):
        for answer in range(32):
            cost = before + (answer ^ pattern).bit_count()
            if cost < price[answer]:
                price[answer] = cost
    return price


def risk_limit(prices, pending, settled):
    return min((prices[t] for t in losing(pending, settled)), default=1000)


def rebuild(n, y, opts, ref, ceiling):
    home = opts[1]
    errors = [y ^ v for v in opts]
    nearest = min(e.bit_count() for e in errors)
    bounds = {
        **{str(i): i for i in RADII},
        "batch": ceiling,
        "personal": nearest,
        "unbounded": n,
        "leaders": None,
    }
    mask = (1 << n) - (1 << 20)

    def top(mistakes):
        fewest = min(mistakes)
        return opts[mistakes.index(fewest)] if mistakes[0] >= fewest + 3 else opts[0]

    def ranks(j):
        return [(e & ((1 << j) - 1)).bit_count() for e in errors]

    plans = dict(
        local=home & mask,
        default=opts[0] & mask,
        knn48=ref & mask,
        wait20=top(ranks(20)) & mask,
        once16=top(ranks(16)) & mask,
        rolling=0,
    )
    paid = {s: 0 for s in bounds}
    for i in range(20, n):
        left = i - 4
        seen = ranks(left)
        suggested = top(seen)
        bit = 1 << i
        plans["rolling"] |= suggested & bit
        if not (home ^ suggested) & bit:
            continue
        prices = min_needed(seen, [((a ^ home) >> left) & 31 for a in opts])
        smallest = min(prices)
        settled_mask = (1 << left) - 1
        for s, cap in bounds.items():
            radius = smallest if cap is None else cap
            if smallest > radius:
                continue
            prior = paid[s] & settled_mask
            bank = 2 * (prior & (y ^ home)).bit_count() - prior.bit_count()
            candidate = 16 | (paid[s] >> left)
            if risk_limit(prices, candidate, bank) > radius:
                paid[s] |= bit
    stops = {}
    for s, r in bounds.items():
        plans[s] = (paid[s] ^ home) & mask
        if r is not None and nearest > r:
            bad = max(
                next(z for z in range(n) if (err & ((1 << (z + 1)) - 1)).bit_count() > r)
                for err in errors
            )
            stops[s] = max(20, bad + 5)
    return nearest, plans, stops


def rates(n, y, base, home, action, veto):
    h = d = points = count = 0
    first = harm = -1
    a = b = 0
    for i in range(20, n):
        bit = 1 << i
        win = not (y ^ action) & bit
        points += win
        h += win - (not (home ^ y) & bit)
        d += win - (not (base ^ y) & bit)
        if (home ^ action) & bit:
            if count == 0:
                first = i
            count += 1
        if h < 0 and harm < 0:
            harm = i
        a = min(a, h)
        b = min(b, d)
    flags = dict(
        score=points,
        borrow=count,
        switched=count > 0,
        ahead=h > 0,
        behind=h < 0,
        debt=a < 0,
        default_debt=b < 0,
        default_loss=d < 0,
        early=veto == 20,
        later=20 < veto < n,
        after=veto >= n,
        caught_late=0 <= harm < veto,
    )
    return {k: int(v) for k, v in flags.items()}, [first, harm, veto, a, b]


def one_group(group, cap):
    hist = Counter()
    counts = {s: Counter() for s in NAMES}
    low = {s: [0, 0] for s in NAMES}
    marks = {s: hashlib.sha256() for s in NAMES}
    size = 0
    for index, who, n, y, opts, ref in group:
        near, actions, stops = rebuild(n, y, opts, ref, cap)
        size += n - 20
        hist[str(near)] += 1
        for tag, value in actions.items():
            fields, where = rates(n, y, opts[0], opts[1], value, stops.get(tag, -1))
            counts[tag].update(fields)
            for j in (0, 1):
                low[tag][j] = min(low[tag][j], where[3 + j])
            for integer in (index, who, n, *where):
                marks[tag].update(integer.to_bytes(2, "little", signed=True))
            marks[tag].update(bytes((value >> j) & 1 for j in range(20, n)))
    return dict(
        size=size,
        radii=dict(hist),
        policies={
            tag: dict(counts[tag], low=low[tag][0], default_low=low[tag][1], trace=marks[tag].hexdigest())
            for tag in NAMES
        },
    )


def verify(folder, path):
    parent = ROOT / "research/evidence/frozen-context.json"
    file = folder / "contexts.gz"
    ledger = sha(file)
    require(ledger == json.loads(parent.read_bytes())["inputs"]["ledger"], "source")
    raw = {}
    with gzip.open(file) as source:
        for line in source:
            entry = json.loads(line)
            name = entry["track"] + "/" + entry["world"]
            raw.setdefault(name, []).append(entry)
    report = json.loads(path.read_bytes())
    caps = {}
    rebuilt = {}
    for model in ("native", "dual64"):
        corpus = {k: list(people(rows, model)) for k, rows in raw.items()}
        top = max(
            min((v ^ y).bit_count() for v in opts)
            for block in corpus.values()
            for _, _, _, y, opts, _ in block
        )
        caps[model] = top
        rebuilt[model] = {}
        for key, group in corpus.items():
            values = one_group(group, top)
            require(values == report["cells"][model][key], model + " " + key)
            rebuilt[model][key] = values
            print(model, key, len(group), flush=True)
    require(
        report
        == dict(
            schema="tfcd.candidate-limit.v1",
            protocol=sha(ROOT / "research/CANDIDATE_LIMIT_PROTOCOL.md"),
            parent=sha(parent),
            ledger=ledger,
            caps=caps,
            limits=list(RADII),
            cells=rebuilt,
        ),
        "full ledger",
    )
    print("Verified every choice, remaining error budget, prefix comparison and rejection time.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    verify(args.folder, args.path)
