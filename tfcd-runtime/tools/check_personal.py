"""Recount per-person scores from the emitted action bits, using only the HAR archive and the ledger."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_disjoint import parse
from check_quorum import bits
from check_validity import ROOT, require, sha

PLAN = "214c5d8805d270816100f00fca8d9595a98183ffeaf5befc63d570c73018223f"
SOURCE = "bb05ef986eda2a6c29334044f492df2a09660516cf70cfe05ea827e16e399af7"
NAMES = [
    "local",
    "short",
    "both",
    "dual",
    "matched",
    "dual_start",
    "matched_start",
    "dual_route",
    "matched_route",
    "dual_covered",
    "matched_covered",
]


def unpack(encoded, n):
    raw = np.unpackbits(np.frombuffer(bytes.fromhex(encoded), dtype=np.uint8))
    require(len(raw) == 8 * ((n + 7) // 8) and not raw[n:].any(), "invalid length or padding")
    return raw[:n]


def examples(har, donor):
    table = {}
    with donor.open() as f:
        for line in f:
            row = json.loads(line)
            if row["variant"] == "dual64":
                table[1 - row["side"], row["world"], row["rep"], row["i"]] = (
                    bits(row, "hold"),
                    bits(row["k64"], "hold"),
                )
    require(len(table) == 240, "missing donor")
    groups = list(parse(har))
    for side, (features, labels, owners) in enumerate(groups):
        source = groups[1 - side][0]
        normalized = (features - source.mean(0)) / source.std(0)
        for rep in range(3):
            for i in range(20):
                rng = np.random.default_rng([25122594, rep, i, side])
                pool = [rng.choice(np.where(labels == v)[0], size=340, replace=False) for v in (0, 1)]
                idx = rng.permutation(np.concatenate(pool))
                for p in sorted(set(owners)):
                    ids = [j for j, row in enumerate(idx) if owners[row] == p]
                    for timeline, rows in (
                        ("file", sorted(ids, key=lambda j: idx[j])),
                        ("shuffled", ids),
                    ):
                        frozen = {
                            past: [a[rows] for a in table[side, past, rep, i]]
                            for past in ("fixed", "reversing")
                        }
                        yield (
                            (side, rep, i, int(p), timeline),
                            labels[idx[rows]],
                            frozen,
                            normalized[idx[rows]],
                        )


def replay(points, answers, providers):
    """Rebuild all arms from a square mask of receipts that were visible at issue time."""
    n = len(points)
    t = np.arange(n)
    old = t[None, :]
    usable = (old % 2 == 1) & (old + 4 < t[:, None])
    count = usable.sum(axis=1)
    cold = count < 5
    ones = usable @ answers.astype(int)
    waiting = cold | (ones == 0) | (ones == count)
    distance = ((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2)

    def nearest(capacity):
        # Check every prior example, newest timestamp first when distances match.
        keep = usable & (old + 4 + 2 * capacity >= t[:, None])
        rank = np.lexsort((-np.broadcast_to(old, distance.shape), np.where(keep, distance, np.inf)))[
            :, :5
        ]
        live = np.take_along_axis(keep, rank, axis=1)
        wins = (live * (2 * answers[rank].astype(int) - 1)).sum(axis=1)
        last = np.where(live, rank, -1).max(axis=1)
        return np.where(wins == 0, (last >= 0) & (answers[last] == 1), wins > 0).astype(int)

    recent = usable & (old + 4 + 6 >= t[:, None])

    def beats(c, h):
        return (recent @ (c == answers).astype(int)) > (recent @ (h == answers).astype(int))

    h, s = nearest(64), nearest(16)
    local = np.where(beats(s, h), s, h)
    return np.stack(
        [
            h,
            s,
            local,
            *providers,
            *(np.where(cold, v, local) for v in providers),
            *(np.where(cold | beats(v, local), v, local) for v in providers),
            *(np.where(waiting, v, local) for v in providers),
        ]
    )


def add(cell, user, a, truth, fixed, answers, cost):
    n = len(truth)
    other = np.flatnonzero(fixed != fixed[0])
    pos = int(other[0]) if len(other) else n
    available = answers[1 : n - 4 : 2]
    stats = cell.setdefault("observations", Counter())
    stats.update(
        queries=n // 2,
        votes=cost,
        streams=1,
        no_second=int(pos == n),
        one_at_five=int(len(set(available[:5])) < 2),
        only_one=int(len(set(available)) < 2),
    )
    relative = a != a[2]
    good = a == truth
    for tag, start, end in (
        ("all", 0, n),
        ("cold", 0, 14),
        ("ready", 14, n),
        ("after", n // 2, n),
        ("onset", n // 2, n // 2 + 8),
        ("second", pos, min(pos + 8, n)),
    ):
        hit = good[:, start:end]
        use = relative[:, start:end]
        row = cell.setdefault("periods", {}).setdefault(
            tag, dict(n=0, hits=Counter(), uses=Counter(), wins=Counter())
        )
        row["n"] += end - start
        for key, arr in (("hits", hit), ("uses", use), ("wins", hit & use)):
            row[key].update(dict(zip(NAMES, np.count_nonzero(arr, axis=1).tolist(), strict=True)))
        if tag in ("all", "cold"):
            bucket = cell.setdefault("ids", {}).setdefault(tag, {}).setdefault(user, Counter())
            bucket.update(
                n=end - start, c=int(hit[5].sum()), both=int(hit[2].sum()), matched=int(hit[6].sum())
            )


def verify_group(group):
    tests = {}
    indices = np.random.default_rng(25122607).integers(0, 15, (10000, 15))
    for tag, people in group.pop("ids").items():
        require(len(people) == 15, "population")
        for ref in ("both", "matched"):
            rows = [people[p] for p in sorted(people)]
            delta = np.array([r["c"] - r[ref] for r in rows])
            fraction = delta / np.array([r["n"] for r in rows])
            ci = np.quantile(fraction[indices].mean(axis=1), [0.025, 0.975])
            tests[f"{tag}/{ref}"] = dict(
                net=int(delta.sum()),
                mean=round(float(fraction.mean()), 12),
                ci95=np.round(ci, 12).tolist(),
                passed=bool(min(ci) > 0),
            )
    group["tests"] = tests
    group["relative"] = tests["all/both"]["passed"] and tests["cold/both"]["passed"]
    group["specific"] = all(v["passed"] for v in tests.values())


def verify(har, donor, folder):
    path = folder / "events.jsonl"
    report = json.loads((folder / "personal.json").read_bytes())
    base = ROOT / "research/evidence/disjoint.json"
    ref = json.loads(base.read_bytes())
    require(
        sha(base) == report["source"] == SOURCE
        and sha(har) == ref["har"]
        and sha(donor) == ref["trace"]
        and sha(path) == report["trace"]
        and sha(ROOT / "research/PERSONAL_PROTOCOL.md") == report["protocol"] == PLAN
        and report["methods"] == NAMES,
        "input",
    )
    groups = {}
    streams = ticks = 0
    with path.open(encoding="ascii") as f:
        for who, fixed, donors, points in examples(har, donor):
            side, rep, i, p, order = who
            n = len(fixed)
            require(n >= 16 and p % 2 == side, "sample size or donor overlap")
            errors = (
                np.random.default_rng([25122606, p, rep, i]).uniform(size=5 * n).reshape((n, 5))[1::2]
                < 0.01
            )
            wrong = errors.sum(axis=1) > 2
            same = errors == wrong[:, None]
            cost = int((3 + (same[:, :3].sum(axis=1) < 3) + (same[:, :4].sum(axis=1) < 3)).sum())
            seen = {}
            for world in ("fixed", "reversing", "masked"):
                y = fixed if world == "fixed" else fixed ^ (np.arange(n) >= n // 2)
                expected = np.zeros(n, dtype=int)
                expected[1::2] = (y if world == "reversing" else fixed)[1::2] ^ wrong
                for past in ("fixed", "reversing"):
                    item = json.loads(next(f))
                    require(
                        (tuple(item["key"]), item["world"], item["past"], item["steps"], item["votes"])
                        == (who, world, past, n, cost),
                        "identity or cost",
                    )
                    answers = unpack(item["answers"], n)
                    require(np.array_equal(answers, expected), "receipt")
                    a = unpack(item["decisions"], len(NAMES) * n).reshape(len(NAMES), n)
                    require(np.array_equal(a, replay(points, answers, donors[past])), "issued actions")
                    require(
                        not a[:3, :6].any()
                        and np.array_equal(a[5:7, :14], a[3:5, :14])
                        and np.all(a[5:7, 14:] == a[2, 14:]),
                        "cold start",
                    )
                    if world == "fixed":
                        seen[past] = a, answers
                    else:
                        prev, prior = seen[past]
                        change = np.flatnonzero(prior != answers)
                        until = int(change[0]) + 5 if len(change) else n
                        require(np.array_equal(prev[:, :until], a[:, :until]), "future report")
                    add(
                        groups.setdefault(f"{order}/{side}/{past}/{world}", {}),
                        p,
                        a,
                        y,
                        fixed,
                        answers,
                        cost,
                    )
                    streams += 1
                    ticks += n
        require(
            not f.read() and streams == 21600 == report["streams"] and ticks == 979200 == report["ticks"],
            "coverage",
        )
    for k, cell in groups.items():
        verify_group(cell)
        require(cell == report["groups"][k], "counts " + k)
    summary = {
        order: {
            m: sum(v[m] for k, v in groups.items() if k.startswith(order + "/") and k.endswith("/fixed"))
            for m in ("relative", "specific")
        }
        for order in ("file", "shuffled")
    }
    require(
        len(groups) == 24 and report["groups"] == groups and summary == report["summary"],
        "combined counts",
    )
    print("Independently verified", streams, ticks, summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("har", "donor", "folder"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    verify(args.har, args.donor, args.folder)
