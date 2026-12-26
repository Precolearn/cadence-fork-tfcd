"""Read frozen binary forecasts without exposing future answers to individual choices."""

import gzip
import json
from pathlib import Path

from fault_eval import demand

from tfcd.artifacts import digest

ROOT = Path(__file__).resolve().parents[1]
PARENT = "123e81dc8c61d12dd30048cd7c22ea7af420a8453648ba5328ca9eb320c60d09"
FIRST = 20
DRAWS = ("real", "repeat", "fresh1", "fresh2", "check1", "check2")
FAMILIES = ("native", "dual64")


def inputs(folder):
    prior = ROOT / "research/evidence/frozen-context.json"
    parent = json.loads(prior.read_bytes())
    tape = folder / "contexts.gz"
    demand(digest(prior) == PARENT and digest(tape) == parent["inputs"]["ledger"], "parent data")
    result = {}
    with gzip.open(tape, "rt") as f:
        for draw in DRAWS:
            for world in ("reversing", "fixed"):
                group = [json.loads(next(f)) for _ in range(20)]
                demand(
                    all(
                        (r["index"], r["track"], r["world"]) == (i, draw, world)
                        for i, r in enumerate(group)
                    ),
                    "order",
                )
                result[draw + "/" + world] = group
        demand(not f.read(), "trailing histories")
    return parent, result


def records(rows, name):
    """Options are default, H, then the remaining banks in numeric order."""
    for row in rows:
        system = row["paths"][name]
        banks = system["banks"].copy()
        forecasts = (banks.pop(system["end"]), system["reads"]["local"], *banks)
        for who in sorted(set(row["person"])):
            indices = [j for j, k in enumerate(row["person"]) if who == k]
            demand(len(indices) > FIRST, "empty tail")

            def select(bits, indices=indices):
                return tuple(int(bits[i]) for i in indices)

            yield (
                row["index"],
                who,
                select(row["truth"]),
                tuple(map(select, forecasts)),
                select(row["refs"]["knn48"]),
            )


def propose(mistakes):
    leader = min(range(len(mistakes)), key=mistakes.__getitem__)
    return leader if mistakes[0] - mistakes[leader] > 2 else 0


def faults(y, options):
    counts = [(0,) * len(options)]
    for t, answer in enumerate(y):
        counts.append(tuple(n + (a[t] != answer) for a, n in zip(options, counts[-1], strict=True)))
    return counts
