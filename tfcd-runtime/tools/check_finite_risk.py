"""Check the unconditional boundary by first fixing how many positions disagree."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from functools import cache
from math import comb
from pathlib import Path

from check_validity import ROOT, require, sha

ALGS = ("lead", "count", "length", "unseen")
FIELDS = [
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
]


@cache
def priority(w, k, n=20):
    return (1 << n) - (1 << (n - k)) * sum(comb(k, i) for i in range(w))


@cache
def distribution(N, n=20):
    # Place all disagreements at random positions first. Then mark their winners.
    marks = sorted({priority(w, k, n) for k in range(n + 1) for w in range(k + 1) if 2 * w >= k + 3})
    ix = {v: i for i, v in enumerate(marks)}
    worst = [(0, 0, 0)] * len(marks)
    sizes = comb(N, n)
    for d in range(1, N + 1):
        bucket = [[0] * len(marks) for _ in range(d + 1)]
        for k in range(3, min(n, d - 1) + 1):
            r = d - k
            if r > N - n:
                continue
            weight = comb(n, k) * comb(N - n, r)
            for w in range(k + 1):
                seen = min(k, w + 1)
                if seen * 2 <= k + 2:
                    continue
                j = ix[priority(seen, k, n)]
                left = weight * comb(k, w)
                for rem in range((r + 1) // 2):
                    bucket[w + rem][j] += left * comb(r, rem)
        for a, line in enumerate(bucket):
            denom = comb(N, d) * comb(d, a)
            s = 0
            for j, v in enumerate(line):
                s += v
                if not s:
                    continue
                amount, extra = divmod(s * sizes, denom)
                require(not extra, "population count")
                worst[j] = max(worst[j], (amount, -a, a - d))
    return [(k, h, -a, -b) for k, (h, a, b) in zip(marks, worst, strict=True)]


@cache
def gate(N, m, n=20):
    prev = (0, 0, 0, 0)
    total = comb(N, n)
    for row in distribution(N, n):
        if 20 * m * row[1] > total:
            return [total, *prev, *row]
        prev = row
    return [total, *prev, 0, 0, 0, 0]


@cache
def risk_by_count(k, r):
    # Enumerate every possible split into early and late wins, rather
    # than using the location of the analytic maximum.
    worst = [0] * (k + 1)
    for wins in range(k + r + 1):
        mass = 0
        for u in range(k, 0, -1):
            # At u=k both k and k-1 early wins can be reported as k.
            for i in (u, u - 1) if u == k else (u - 1,):
                if wins - i >= 0 and 2 * (wins - i) < r:
                    mass += comb(wins, i) * comb(k + r - wins, k - i)
            worst[u] = max(worst[u], mass)
    return worst, comb(k + r, k)


@cache
def certified(k, r, m, u, N):
    if u * 2 <= k + 2:
        return ()
    methods = ["lead"]
    if r:
        row, den = risk_by_count(k, r)
        if row[u] * m * 20 <= den:
            methods.append("count")
    if priority(u, k) <= gate(N, m)[1]:
        methods.append("length")
    require((k + 1) < 40 * m, "unseen case")
    return tuple(methods)


def evaluate(good):
    number = len(good) - 1
    n = len(good[0])
    hits = [sum(a[20:]) for a in good]
    results = [[] for _ in ALGS]
    for j in range(-1, 20):
        choices = {a: (0, 0) for a in ALGS}
        for i in range(1, number + 1):
            key = good[i]
            diffs = [p for p in range(20) if good[0][p] != key[p]]
            a = sum((not key[p]) if p == j else key[p] for p in diffs)
            k = len(diffs)
            r = sum(key[p] != good[0][p] for p in range(20, n))
            for alg in certified(k, r, number, a, n):
                if 2 * a - k > choices[alg][0]:
                    choices[alg] = (2 * a - k, i)
        for h, alg in enumerate(ALGS):
            results[h].append(choices[alg][1])
    accounts = {}
    for alg, series in zip(ALGS, results, strict=True):
        count = [hits[j] for j in series]
        u, worst = count[0], min(count)
        flags = (
            u,
            worst,
            series[0] != 0,
            series[0] == 1,
            u > hits[0],
            u < hits[0],
            worst < hits[0],
            len(set(count)) >= 2,
            max(0, hits[0] - worst),
            any(series),
            all(series),
        )
        accounts.update({alg + "_" + key: int(z) for key, z in zip(FIELDS, flags, strict=True)})
    return accounts, bytes(j for row in results for j in row)


def rebuild(rows, arm, certificates):
    tallies = defaultdict(Counter)
    stamps = defaultdict(hashlib.sha256)
    people = defaultdict(Counter)
    for row in rows:
        groups = defaultdict(list)
        for t, p in enumerate(row["person"]):
            groups[str(p)].append(t)
        require(len(groups) == 9, "holdout")
        path = row["paths"][arm]
        z = path["banks"]
        i = path["end"]
        base = z[i]
        h = path["reads"]["local"]
        allvotes = [base, h, *z[:i], *z[i + 1 :]]
        people_truth = row["truth"]
        yes = [
            [a == b for a, b in zip(people_truth, s, strict=True)]
            for s in [*allvotes, row["refs"]["knn48"], row["refs"]["knn64"]]
        ]
        for person in sorted(groups, key=int):
            js = groups[person]
            require(len(js) >= 40, "planned window")
            first = js[:40]
            front = sorted(first, key=lambda t: int(yes[0][t]) - int(yes[1][t]))
            for tag, order in (
                ("fixed40-all", first),
                ("fixed40-local", first),
                ("known-all", js),
                ("known-local", js),
                ("arranged-local", front),
            ):
                order_flags = [[v[t] for t in order] for v in yes]
                good = order_flags[:-2] if tag.endswith("-all") else order_flags[:2]
                accounts, record = evaluate(good)
                certificates[len(order), len(good) - 1] = gate(len(order), len(good) - 1)
                accounts.update(
                    persons=1,
                    size=len(order) - 20,
                    settled=sum(order_flags[0][20:]),
                    local=sum(order_flags[1][20:]),
                    knn48=sum(order_flags[-2][20:]),
                    knn64=sum(order_flags[-1][20:]),
                )
                tallies[tag].update(accounts)
                if tag == "fixed40-all":
                    people[person].update(accounts)
                stamps[tag].update(record)
    out = {}
    for key, tally in tallies.items():
        data = dict(tally)
        data["passed"] = {
            k: tally[k + "_worst"] >= tally["knn48"] and not tally[k + "_risk"] for k in ALGS
        }
        data["trace"] = stamps[key].hexdigest()
        if key == "fixed40-all":
            data["people"] = {k: dict(v) for k, v in people.items()}
        out[key] = data
    return out


def verify(folder, path):
    prior = ROOT / "research/evidence/frozen-context.json"
    old = json.loads(prior.read_bytes())
    file = folder / "contexts.gz"
    require(sha(file) == old["inputs"]["ledger"], "file")
    certs = {}
    result = json.loads(path.read_bytes())
    cases = {}
    with gzip.open(file, "rt") as g:
        for track in ("real", "repeat", "fresh1", "fresh2", "check1", "check2"):
            for regime in ("reversing", "fixed"):
                key = track + "/" + regime
                print(key, flush=True)
                block = [json.loads(next(g)) for _ in range(20)]
                require(
                    all(
                        (r["index"], r["world"], r["track"]) == (i, regime, track)
                        for i, r in enumerate(block)
                    ),
                    "order",
                )
                cases[key] = {}
                for name in ("native", "original64", "dual24", "dual64"):
                    got = rebuild(block, name, certs)
                    require(got == result["cells"][key][name], name + "/" + key)
                    cases[key][name] = got
        require(not g.read(), "ledger end")
    require(
        result
        == dict(
            schema="tfcd.finite-risk.v1",
            protocol=sha(ROOT / "research/FINITE_RISK_PROTOCOL.md"),
            parent=sha(prior),
            ledger=sha(file),
            prefix=20,
            alpha=[1, 20],
            primary=["dual64", "fixed40-all", "length"],
            bounds={f"{n}/{m}": v for (n, m), v in certs.items()},
            cells=cases,
        ),
        "full report",
    )
    print(
        "Verified", len(certs), "risk frontiers, all order controls, changed reports and personal scores."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("path", type=Path)
    args = cli.parse_args()
    verify(args.folder, args.path)
