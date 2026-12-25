"""Exact finite-population risk of adopting a frozen alternative after a single noisy prefix."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from functools import cache
from math import comb
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from frozen_context_scores import BASE, DRAWS_ALL, ROOT, bits

from tfcd.artifacts import digest

PLAN = "de8b548b9a55c382b20cbdb0f6f886c1a8cfdce1270d0c952a759ee3025433a7"
PARENT = "123e81dc8c61d12dd30048cd7c22ea7af420a8453648ba5328ca9eb320c60d09"
PREFIX = 20
ALPHA_INV = 20
FILTERS = ("lead", "count", "length", "unseen")


@cache
def rank(k, w, n=PREFIX):
    demand(0 <= w <= k <= n, "sign count")
    # Fixed integer ordering only. Fair coins are not an assumption about replies.
    return sum(comb(k, i) for i in range(w, k + 1)) << (n - k)


@cache
def worst_histogram(N, n=PREFIX):
    """Worst number of harmful prefixes at every cutoff, plus an attaining population."""
    demand(1 <= n < N, "horizon")
    ranks = sorted({rank(k, u, n) for k in range(n + 1) for u in range(k + 1) if 2 * u - k > 2})
    index = {q: i for i, q in enumerate(ranks)}
    bad = [(0, 0, 0)] * len(ranks)
    choose = [[comb(a, k) for k in range(n + 1)] for a in range(N + 1)]
    items = []
    for i in range(n + 1):
        for j in range(n - i + 1):
            k = i + j
            u = i + int(j > 0)
            if 2 * u - k > 2:
                items.append((i, j, n - k, index[rank(k, u, n)]))
    for a in range(N + 1):
        for b in range(N - a + 1):
            c = N - a - b
            counts = [0] * len(ranks)
            for i, j, e, idx in items:
                if a - i < b - j and i <= a and j <= b and e <= c:
                    counts[idx] += choose[a][i] * choose[b][j] * choose[c][e]
            total = 0
            for index_, number in enumerate(counts):
                total += number
                if total > bad[index_][0]:
                    bad[index_] = (total, a, b)
    return tuple((key, *row) for key, row in zip(ranks, bad, strict=True))


@cache
def certificate(N, m, n=PREFIX):
    demand(m >= 1, "family size")
    total = comb(N, n)
    best = (0, 0, 0, 0)
    fail = None
    for record in worst_histogram(N, n):
        if record[1] * ALPHA_INV * m > total:
            fail = record
            break
        best = record
    return (total, *best, *(fail or (0, 0, 0, 0)))


@cache
def conditional_mass(k, r, u):
    """Maximized over population labels, conditional on k seen and r pending disagreements."""
    demand(k >= 1 and r >= 1 and 1 <= u <= k, "conditional sample")
    # t true wins suffice after a false report. The worst total is t+b,
    # where b is the most wins possible in a strictly losing suffix.
    t = u - 1
    a = t + (r - 1) // 2
    total = comb(k + r, k)
    hit = sum(comb(a, i) * comb(k + r - a, k - i) for i in range(t, k + 1))
    return hit, total


@cache
def threshold(k, r, m):
    if r == 0:
        return k + 1
    for u in range((k + 2) // 2 + 1, k + 1):
        ways, total = conditional_mass(k, r, u)
        if ALPHA_INV * m * ways <= total:
            return u
    return k + 1


@cache
def limits(N, k, r, m):
    # At r=1 false reports can reveal k wins even when two losses are present.
    demand(
        k <= PREFIX and 0 <= r <= N - PREFIX and 2 * ALPHA_INV * m > k + 1, "unknown-count lower bound"
    )
    step = (k + 2) // 2 + 1
    bound = certificate(N, m)[1]
    low = next((u for u in range(step, k + 1) if rank(k, u) <= bound), k + 1)
    return (step, threshold(k, r, m), low, k + 1)


def compare(correct):
    """Row zero is the settled default. Column zero of each answer has no corruption."""
    m = correct.shape[0] - 1
    N = correct.shape[1]
    demand(m >= 1 and N > PREFIX and correct.dtype == np.bool_, "candidate matrix")
    before = correct[:, :PREFIX]
    diff = before[1:].astype(int) - before[0]
    counts = np.count_nonzero(diff, axis=1)
    wins = (diff == 1).sum(axis=1)
    observed = np.column_stack((wins, wins[:, None] - diff))
    pending = correct[:, PREFIX:]
    future = np.count_nonzero(pending[1:] != pending[0], axis=1)
    gates = np.asarray([limits(N, int(k), int(r), m) for k, r in zip(counts, future, strict=True)]).T
    gains = 2 * observed - counts[:, None]
    eligible = observed[None, :, :] >= gates[:, :, None]
    selected = np.where(eligible, gains[None, :, :], 0)
    choice = np.concatenate((np.zeros((len(FILTERS), 1, PREFIX + 1), int), selected), axis=1).argmax(1)
    performance = pending.sum(1)
    actual = performance[choice]
    scores = {}
    for j, mode in enumerate(FILTERS):
        picked = choice[j]
        hits = actual[j]
        report = [
            hits[0],
            min(hits),
            picked[0] != 0,
            picked[0] == 1,
            hits[0] > performance[0],
            hits[0] < performance[0],
            min(hits) < performance[0],
            max(hits) != min(hits),
            max(0, performance[0] - min(hits)),
            np.any(picked != 0),
            np.all(picked != 0),
        ]
        scores[mode] = list(map(int, report))
    return scores, choice


FIELDS = (
    "clean",
    "worst",
    "changed",
    "chose_h",
    "improved",
    "hurt",
    "risk",
    "sensitive",
    "deficit",
    "possible",
    "certain",
)


def panels(row, family):
    path = row["paths"][family]
    truth = bits(row["truth"])
    end = path["end"]
    labels = np.vstack(
        [
            bits(path["banks"][end]),
            bits(path["reads"]["local"]),
            *[bits(x) for j, x in enumerate(path["banks"]) if j != end],
        ]
    )
    good = labels == truth
    refs = np.vstack([good[:2], *[bits(row["refs"]["knn" + n]) == truth for n in ("48", "64")]])
    ids = np.array(row["person"])
    for who in np.unique(ids):
        own = np.flatnonzero(ids == who)
        demand(len(own) >= 40, "forty planned")
        for case, ix in (("fixed40", own[:40]), ("known", own)):
            ref = refs[:, ix[PREFIX:]].sum(1).tolist()
            for name, flags in (("all", good[:, ix]), ("local", good[:2, ix])):
                outcomes, chosen = compare(flags)
                yield case, name, str(who), len(flags) - 1, len(ix), ref, outcomes, chosen
        flags = good[:2, own[:40]]
        order = np.argsort(flags[0].astype(int) - flags[1], kind="stable")
        value, decision = compare(flags[:, order])
        late = refs[:, own[:40][order[PREFIX:]]].sum(1).tolist()
        yield "arranged", "local", str(who), 1, 40, late, value, decision


def aggregate(rows, family, used):
    sums = defaultdict(Counter)
    tapes = defaultdict(bytearray)
    people = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        for case, kind, person, m, n, ref, results, chosen in panels(row, family):
            used.add((n, m))
            name = case + "-" + kind
            tapes[name].extend(chosen.astype("u1").tobytes())
            obj = dict(
                persons=1, size=n - PREFIX, settled=ref[0], local=ref[1], knn48=ref[2], knn64=ref[3]
            )
            for alg, line in results.items():
                for k, v in zip(FIELDS, line, strict=True):
                    obj[alg + "_" + k] = v
            sums[name].update(obj)
            if case == "fixed40" and kind == "all":
                people[name][person].update(obj)
    output = {}
    for tag, records in sums.items():
        data = dict(records)
        demand(records["persons"] == 180 and records["unseen_possible"] == 0, "coverage")
        data["passed"] = {
            f: data[f + "_worst"] >= data["knn48"] and data[f + "_risk"] == 0 for f in FILTERS
        }
        data["trace"] = hashlib.sha256(tapes[tag]).hexdigest()
        if tag in people:
            data["people"] = {k: dict(v) for k, v in people[tag].items()}
        output[tag] = data
    return output


def score(folder):
    parent = ROOT / "research/evidence/frozen-context.json"
    old = json.loads(parent.read_bytes())
    ledger = folder / "contexts.gz"
    demand(
        digest(parent) == PARENT
        and digest(ROOT / "research/FINITE_RISK_PROTOCOL.md") == PLAN
        and digest(ledger) == old["inputs"]["ledger"],
        "pinned sources",
    )
    used = set()
    cells = {}
    with gzip.open(ledger, "rt") as f:
        for task in DRAWS_ALL:
            for world in ("reversing", "fixed"):
                tag = task + "/" + world
                rows = [json.loads(next(f)) for _ in range(20)]
                demand(
                    all(
                        (r["track"], r["world"], r["index"]) == (task, world, i)
                        for i, r in enumerate(rows)
                    ),
                    "history",
                )
                cells[tag] = {}
                for family in BASE:
                    part = aggregate(rows, family, used)
                    previous = old["cells"][tag][family]["totals"]
                    for arm, alt in (("known-all", "plus"), ("known-local", "either")):
                        demand(
                            all(
                                part[arm]["lead_" + key] == previous["choices"][alt + "_" + key]
                                for key in ("clean", "worst", "hurt", "risk", "changed", "improved")
                            ),
                            "prior choice",
                        )
                        demand(
                            all(
                                part[arm][k] == previous["tail"][k]
                                for k in ("size", "settled", "knn48", "knn64")
                            ),
                            "prior tail",
                        )
                    cells[tag][family] = part
                r = cells[tag]["dual64"]["fixed40-all"]
                print(
                    tag, r["length_changed"], r["length_clean"], r["length_risk"], r["passed"], flush=True
                )
        demand(not f.read(), "end of ledger")
    return dict(
        schema="tfcd.finite-risk.v1",
        protocol=PLAN,
        parent=PARENT,
        ledger=digest(ledger),
        prefix=PREFIX,
        alpha=[1, ALPHA_INV],
        primary=["dual64", "fixed40-all", "length"],
        bounds={f"{N}/{m}": list(certificate(N, m)) for N, m in sorted(used)},
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder))
