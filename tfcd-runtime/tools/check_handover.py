"""Validate transfer histories from the sensor archive and the frozen decision log."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_confirmed import schedule
from check_disjoint import draw, parse
from check_paired import predictions
from check_quorum import MODES, bits, honesty
from check_validity import ROOT, require, sha

PLAN = "d19e0cf4c8909b0ee62de697f3135034b8d303875c82f08ebf0d086e9da907d8"
SOURCE = "bb05ef986eda2a6c29334044f492df2a09660516cf70cfe05ea827e16e399af7"
NAMES = ("local", "shared", "recent", "settled", "window", "paired")
QUOTA = "dafaf61f299ec2621a8dce004aa6f69656a6b1847ce0a6907f94a3225e2e3589"


def picked(name, c, h, mask, observed):
    if name == "local":
        return h
    if name == "shared":
        return c
    gap = (c == observed).astype(int) - (h == observed).astype(int)
    t = np.arange(len(c))
    if name == "window":
        start = (t - 11).clip(min=0)
        end = (t - 4).clip(min=0)
        disputes = np.r_[0, np.cumsum(c != h)]
        wins = np.r_[0, np.cumsum((gap > 0) & (mask == 1))]
        # The pessimistic bound is all disputes minus twice the observed C victories.
        better = 2 * (wins[end] - wins[start]) > (disputes[t] - disputes[start]) + 2
    else:
        ids = np.flatnonzero(mask)
        count = np.searchsorted(ids, t - 4)
        length = 8 if name == "settled" else 3
        net = np.r_[0, np.cumsum(gap[ids])]
        better = net[count] - net[(count - length).clip(min=0)] > (2 if length == 8 else 0)
    return np.where(better, c, h)


def equal_plan(phase):
    plan = list(range(64))
    available = phase
    for t in range(64, 680):
        available += 276
        if available >= 616:
            available -= 616
            plan.append(t)
    require(len(plan) == 340 and available == phase, "charge")
    return plan


def check_rows(f, who, x, y, users, c, world, cell, quota):
    side, past, rep, i = who
    seed = 25122602 if quota else 25122601
    phase = int(np.random.default_rng([seed, rep, i, 1]).integers(0, 616 if quota else 4))
    plan = equal_plan(phase) if quota else [t for t in range(680) if t < 64 or t % 4 == phase]
    noise = np.random.default_rng([seed, rep, i, 2]).uniform(size=(680, 5))
    base = None
    prefix = []
    for name in NAMES[:-1] if quota else NAMES:
        r = json.loads(next(f))
        require(
            (r["side"], r["prior"], r["current"], r["rep"], r["i"], r["method"], r["case"])
            == (side, past, world, rep, i, name, "lag4"),
            "sequence order",
        )
        action = bits(r, "actions")
        if name == "paired":
            orig, mask, reported, cost, age, accepted = base
            good = (action == y).astype(int)
            require(
                np.array_equal(bits(r, "queries"), mask)
                and np.array_equal(bits(r, "judgments"), mask * (action == reported))
                and (cost, age, accepted) == (r["votes"], r["oldest"], r["accepted"]),
                "paired reattribution",
            )
        else:
            good, mask, _, wrong, age, accepted = schedule(r, y, plan, noise, burst=0 if quota else 2)
            reported = y ^ wrong
            if name == "local":
                base = action, mask, reported, r["votes"], age, accepted
        for mode in MODES:
            require(
                np.array_equal(bits(r, mode), honesty(good, mask, mode, 0)), "altered ordinary result"
            )
        h = dict(predictions(x, x, mask, reported))[64][:680]
        require(
            np.array_equal(h, bits(r, "local"))
            and np.array_equal(action, picked(name, c, h, mask, reported)),
            "local reconstruction or future report",
        )
        if quota:
            take = mask.astype(bool)
            decoded = action ^ (1 - bits(r, "judgments"))
            require(
                np.array_equal(mask, base[1])
                and np.array_equal(h, base[0])
                and mask.sum() == 340
                and r["votes"] == base[3]
                and np.array_equal(decoded[take], base[2][take]),
                "quota identity",
            )
        prefix.append((action[:165].tobytes(), mask[:165].tobytes(), h[:165].tobytes()))
        orig, initial = base[:2]
        summary = cell.setdefault(name, {})
        counts = summary.setdefault("total", Counter())
        counts.update(
            votes=r["votes"],
            queries=int(mask.sum()),
            changed_queries=int((mask != initial).sum()),
            warm=int(good[:60].sum()),
        )
        if world == "reversing":
            counts.update(on=0, back=0)
        for t in range(60, 680):
            hit = int(good[t])
            a = action[t] != h[t]
            same_result = int(h[t] == y[t])
            counts.update(
                correct=hit,
                uses=int(a),
                wins=int(a) * hit,
                gain=hit - same_result,
                path=same_result - int(orig[t] == y[t]),
                different=int(orig[t] != h[t]),
            )
            if world == "reversing":
                if 160 <= t < 180 or 420 <= t < 440:
                    counts["on"] += hit
                if 300 <= t < 320 or 560 <= t < 580:
                    counts["back"] += hit
            summary.setdefault("people", {}).setdefault(str(users[t]), Counter()).update(n=1, hits=hit)
    return prefix


def verdict(cell, reversing, quota):
    head = cell["recent"]
    names = sorted(head["people"], key=int)
    idx = np.random.default_rng(25122602).integers(0, 15, size=(10000, 15))
    tests = {}
    for name in ("local", "shared"):
        ref = cell[name]["people"]
        n = np.array([ref[p]["n"] for p in names])
        delta = np.array([head["people"][p]["hits"] - ref[p]["hits"] for p in names])
        require(len(names) == 15 and n.sum() == 37200 and min(n) > 0, "population")
        fractions = delta / n
        tests[name] = dict(
            mean=float(fractions.mean()),
            net=int(delta.sum()),
            ci95=np.quantile(fractions[idx].mean(axis=1), [0.025, 0.975]).tolist(),
        )
    for row in cell.values():
        s = row["total"]
        require(
            s["gain"] == 2 * s["wins"] - s["uses"]
            and s["gain"] + s["path"] == s["correct"] - cell["local"]["total"]["correct"],
            "attribution",
        )
    for name in cell if quota else ("paired",):
        values = cell[name]["total"]
        require(
            values["different"] == values["changed_queries"] == values["path"] == 0, "paired identity"
        )
    flags = dict(
        lead=tests["local"]["ci95"][0] > (0.0 if reversing else -0.02),
        retained=tests["shared"]["net"] >= 0,
        budget=2 * head["total"]["queries"] <= 40800,
    )
    return dict(tests=tests, gates=flags, passed=all(flags.values()))


def verify(har, donor, folder, *, quota=False):
    study = "quota" if quota else "handover"
    source = ROOT / "research/evidence/disjoint.json"
    old = json.loads(source.read_bytes())
    file = folder / "events.jsonl"
    result = json.loads((folder / (study + ".json")).read_bytes())
    require(
        sha(source) == SOURCE == result["source"]
        and sha(har) == old["har"]
        and sha(donor) == old["trace"]
        and sha(file) == result["trace"]
        and sha(ROOT / f"research/{study.upper()}_PROTOCOL.md")
        == (QUOTA if quota else PLAN)
        == result["protocol"],
        "manifest",
    )
    votes = {}
    with donor.open() as f:
        for line in f:
            row = json.loads(line)
            if row["variant"] == "dual64":
                votes[row["side"], row["world"], row["rep"], row["i"]] = bits(row, "hold")
    require(len(votes) == 240, "donor coverage")
    pools = list(parse(har))
    groups = {}
    checks = {}
    n = 0
    with file.open() as f:
        for side in (1, 0):
            training = pools[side][0]
            avg, scale = training.mean(axis=0), training.std(axis=0)
            prefixes = {}
            for now in ("fixed", "reversing"):
                for rep in range(3):
                    for i in range(20):
                        x, y, p = draw(pools[side], side, rep, i, avg, scale)
                        if now == "reversing":
                            y[160:300] ^= 1
                            y[420:560] ^= 1
                        for past in ("fixed", "reversing"):
                            who = (side, past, rep, i)
                            c = votes[1 - side, past, rep, i]
                            key = f"{side}/{past}/{now}"
                            current = check_rows(
                                f, who, x, y, p, c, now, groups.setdefault(key, {}), quota
                            )
                            if now == "fixed":
                                prefixes[who] = current
                            else:
                                require(
                                    current == prefixes[who],
                                    "change anticipated before a returned outcome",
                                )
                            n += 5 if quota else 6
                            if rep == 2 and i == 19:
                                checks[key] = verdict(groups[key], now == "reversing", quota)
                print("Checked", side, now, n, flush=True)
        require(not f.read() and n == (2400 if quota else 2880) == result["streams"], "coverage")
    require(
        result["groups"] == groups
        and result["checks"] == checks
        and result["passed"] == all(v["passed"] for v in checks.values()),
        "score",
    )
    print("Verified transfer", n, result["passed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("har", "donor", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--quota", action="store_true")
    args = cli.parse_args()
    verify(args.har, args.donor, args.out, quota=args.quota)
