"""Independently reconstruct an identical post-warmup panel across all calibration conditions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import validity_inputs as inputs
from check_handset import SOURCE, parse
from check_late_audit import step
from check_reference import history_neighbors, replay
from check_return import matched
from check_scope import grade
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture
from tfcd.session import AuditSession

LOCK = "317bb538d812faace78f05cc6e525cbcd466c268d07316557c20cc9dfd07362c"


def samples(y, p, r):
    def seeded(k):
        return np.random.default_rng([25122527, p, r, k])

    rng = seeded(0)
    warm = seeded(2)
    t = []
    heads = []
    for label in range(2):
        eligible = np.where(y == label)[0]
        t.extend(rng.choice(eligible[16:], size=36, replace=False).tolist())
        words = list(eligible[:16])
        warm.shuffle(words)
        heads.append(words)
    t.sort()
    mixed = t.copy()
    seeded(1).shuffle(mixed)
    q = seeded(3)
    a, b = int(q.integers(21, 35)), int(q.integers(53, 71))
    bad = seeded(4).uniform(size=88) < 0.10
    heads.append([heads[i % 2][i // 2] for i in range(16)])
    for order, batch in (("ordered", t), ("shuffled", mixed)):
        for name, h in zip(("sit", "stand", "both"), heads, strict=True):
            ids = h + batch
            base = y[ids]
            for kind in ("fixed", "reverse", "noisy", "masked"):
                truth = base.copy()
                if kind != "fixed":
                    truth[a:b] ^= 1
                seen = base if kind == "masked" else truth.copy()
                if kind == "noisy":
                    seen[bad] = 1 - seen[bad]
                yield order, name, ids, kind, truth, seen, [] if kind == "fixed" else [a, b]


def check(model, points, r, cell):
    native = AuditSession(model, guarded=True)
    scoped = r["scoped"]
    book = cell.setdefault("details", Counter())
    init = set(r["reported"][:16])
    book.update(streams=1, both_bits=len(init) == 2)
    for i, y in enumerate(r["truth"]):
        c = step(native, points, r["reported"][i - 1] if i else None, i)
        require(c.action == r["native"][i], "native replay")
        expected = scoped["action"][i]
        if i >= 16 and not scoped["flag"][i] and r["candidate"][i] != r["history"][i]:
            expected = r["local"][i]
        require(expected == r["strict"][i], "strict comparator")
        action = r["gate"][i]
        if scoped["support"][i] and r["warning"][i]:
            action = r["local"][i]
        require(action == r["alternative"][i], "different diagnostic")
        if i >= 16:
            book.update(
                unknown_steps=y not in init,
                flagged_unknown=y not in init and bool(scoped["flag"][i]),
                personal_right=r["history"][i] == y,
                alternative=action == y,
            )
    for key, flags in (("personal", r["warning"]), ("limited", scoped["flag"])):
        tally = cell.setdefault(key, Counter())
        tally["steps"] += flags[16:].count(1)
        if r["changes"]:
            a, b = r["changes"]
            start = next((j for j, v in enumerate(flags[a:b]) if v), None)
            end = next((j for j, v in enumerate(flags[b:]) if not v), None)
            good = start in range(1, 9)
            clear = end in range(1, 9)
            tally.update(
                early=good,
                clear=clear,
                both=good and clear,
                already_on=start == 0,
                already_off=end == 0,
                never_on=start is None,
                never_off=end is None,
            )


def verify(archive, folder):
    ledger = folder / "events.jsonl"
    result = json.loads((folder / "calibration.json").read_bytes())
    require(
        sha(archive) == result["source"] == SOURCE
        and sha(ROOT / "research/CALIBRATION_PROTOCOL.md") == result["protocol"] == LOCK
        and sha(ledger) == result["trace"],
        "fingerprints",
    )
    people, _ = parse(archive)
    models, _, _ = fixture()
    n = 0
    groups = {}
    with ledger.open() as f:
        for p in range(1630, 1651):
            x, y, votes = people[p]
            for rep in range(16):
                for order, start, ids, kind, truth, z, cuts in samples(y, p, rep):
                    row = json.loads(next(f))
                    require(
                        (
                            p,
                            rep,
                            order,
                            start,
                            kind,
                            16,
                            "phone",
                            ids,
                            cuts,
                            truth.tolist(),
                            z.tolist(),
                            votes[ids].tolist(),
                        )
                        == tuple(
                            row[k]
                            for k in (
                                "person",
                                "repeat",
                                "order",
                                "start",
                                "world",
                                "warm",
                                "data",
                                "pick",
                                "changes",
                                "truth",
                                "reported",
                                "vote",
                            )
                        ),
                        "schedule",
                    )
                    require(
                        len(set(ids)) == 88
                        and len(row["native"]) == len(row["strict"]) == len(row["alternative"]) == 88,
                        "coverage",
                    )
                    if kind == "fixed":
                        source = inputs.geometry(x[ids], 16)
                        nearest = history_neighbors(x[ids], 16)
                        fixed = row
                    if kind == "masked":
                        matched(fixed, row, 88)
                        require(fixed["alternative"] == row["alternative"], "hidden intervention leak")
                    inputs.verify_votes(row, source)
                    replay(row, nearest, {})
                    cell = groups.setdefault(f"{order}/{start}", {}).setdefault(kind, {})
                    grade(row, cell, fixed)
                    check(models[(p - 1630) % 20], x[ids], row, cell)
                    n += 1
            print("Verified", p, n, flush=True)
        require(
            not f.read() and n == result["streams"] == 8064 and n * 88 == result["ticks"], "ledger size"
        )
    require(result["groups"] == groups, "statistics")
    checks = {}
    for source in ("limited", "personal"):
        good = {}
        for k in ("shuffled", "ordered"):
            cells = groups[k + "/both"]
            base = cells["fixed"][source]["steps"]
            raw = cells["reverse"][source]
            good[k] = 100 * base <= 2 * 24192 and raw["early"] >= 303 and raw["clear"] >= 303
        checks[source] = {"orders": good, "passed": all(good.values())}
    require(result["checks"] == checks, "primary screens")
    print("Verified 8,064 paired warmups and both alarms", checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    verify(args.archive, args.folder)
