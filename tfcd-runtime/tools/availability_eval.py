"""Measure the value of external answers by what was available before each decision."""

import argparse
import hashlib
import json
from collections import Counter, deque
from pathlib import Path

import numpy as np
from check_disjoint import draw, parse
from check_quorum import bits
from check_validity import ROOT, require, sha

PLAN = "8d6e6437a4fe7ba76ae32d4e9b5dd8b0b5d7999aff269dda81d4603fef12dc4c"
SOURCE = "200cf744f4a6fb56e103c7c097bc85014f1872c7073790fda10b02f031afb6a9"
PROTOCOL = ROOT / "research/AVAILABILITY_PROTOCOL.md"
PARENT = ROOT / "research/evidence/substitution.json"
NAMES = ("local", "short", "both", "use_dual", "use_early", "cold", "dual", "matched", "native", "early")
CASES = ("even", "random", "late", "common", "stale")


def compare(current, base, ask, reports, lag):
    """Only history already settled when this action is issued."""
    result = np.empty_like(base)
    latest = deque(maxlen=3)
    for t in range(len(base)):
        result[t] = current[t] if sum(latest) > 0 else base[t]
        j = t - lag
        if j >= 0 and ask[j]:
            latest.append(int(current[j] == reports[j]) - int(base[j] == reports[j]))
    return result


def reconstruct(row):
    mask = bits(row, "queries")
    reports = bits(row, "labels")
    lag = 8 if row["case"] == "late" else 4
    p = {
        name: bits(row["actions"], name)
        for name in ("short", "local", "dual", "early", "matched", "native")
    }
    prior = np.flatnonzero(mask)
    available = np.searchsorted(prior, np.arange(680) - lag)
    require(mask.sum() == 340 and np.all(mask[:64]), "budget")
    require(np.flatnonzero(available >= 5)[0] == lag + 5, "receipt clock")

    def checked(a, b):
        result = compare(a, b, mask, reports, lag)
        delta = np.cumsum(
            np.r_[0, (a[prior] == reports[prior]).astype(int) - (b[prior] == reports[prior]).astype(int)]
        )
        choice = delta[available] > delta[(available - 3).clip(min=0)]
        require(np.array_equal(result, np.where(choice, a, b)), "future receipt or wrong action")
        return result

    out = {"local": p["local"], "short": p["short"]}
    for source, destination in (("short", "both"), ("early", "use_early"), ("dual", "use_dual")):
        out[destination] = checked(p[source], p["local"])
        require(np.array_equal(out[destination], bits(row["actions"], "use_" + source)), "prior policy")
    out["cold"] = np.where(available < 5, p["dual"], out["both"])
    for name in ("dual", "early", "matched", "native"):
        routed = checked(p[name], out["both"])
        out[name] = np.where(available < 5, p[name], routed)
    expected = np.r_[np.zeros(lag + 1, dtype=int), np.cumsum(mask)[: 679 - lag]]
    require(np.array_equal(expected, available), "counts")
    return np.stack([out[k] for k in NAMES]), available, mask, reports, lag


def truths(har):
    for side, group in enumerate(parse(har)):
        for rep in range(3):
            for i in range(20):
                key = (side, rep, i)
                _, y, person = draw(group, *key, 0, 1)
                order = np.random.default_rng([25122603, *key, 1]).permutation(680)
                rng = np.random.default_rng([25122603, *key, 2])
                cuts = [int(rng.integers(start, start + 64)) for start in (128, 268, 388, 528)]
                y = y[order]
                flip = y.copy()
                for a, b in (cuts[:2], cuts[2:]):
                    flip[a:b] ^= 1
                yield key, cuts, person[order], (y, flip)


def collect(group, users, correct, switched, delivered):
    slot = np.searchsorted([1, 5, 16, 64], delivered, side="right")
    for i, name in enumerate(("empty", "forming", "five", "sixteen", "full", "cold", "ready", "scored")):
        if i < 5:
            keep = slot == i
        else:
            keep = {"cold": delivered < 5, "ready": delivered >= 5, "scored": np.arange(680) >= 60}[name]
        size = int(keep.sum())
        counts = group.setdefault(name, {})
        total = counts.setdefault("total", {})
        hits = correct[:, keep]
        changed = switched[:, keep]
        for method, n, u, w in zip(
            NAMES, hits.sum(axis=1), changed.sum(axis=1), (hits & changed).sum(axis=1), strict=True
        ):
            total.setdefault(method, Counter()).update(n=size, hits=int(n), uses=int(u), wins=int(w))
        if i >= 5:
            for person in np.unique(users):
                subset = keep & (users == person)
                stats = counts.setdefault("people", {}).setdefault(int(person), Counter())
                stats.update(n=int(subset.sum()))
                stats.update(dict(zip(NAMES, correct[:, subset].sum(axis=1).tolist(), strict=True)))


def summarize(group, changing):
    for name, stats in group.items():
        total = stats["total"]
        for v in total.values():
            require(v["hits"] - total["both"]["hits"] == 2 * v["wins"] - v["uses"], "attribution")
        if "people" not in stats:
            continue
        people = stats.pop("people")
        ordered = [people[p] for p in sorted(people)]
        require(len(people) == 15 and min(p["n"] for p in ordered) > 0, "person support")
        cases = {}
        lower = {}
        for ref in ("both", "matched", "early", "native", "cold"):
            gaps = np.array([(p["dual"] - p[ref]) / p["n"] for p in ordered])
            draws = np.random.default_rng(25122605).choice(gaps, size=(10000, 15))
            interval = np.percentile(draws.mean(axis=1), [2.5, 97.5])
            lower[ref] = float(interval[0])
            cases[ref] = dict(
                net=total["dual"]["hits"] - total[ref]["hits"],
                mean=round(float(gaps.mean()), 12),
                ci95=interval.round(12).tolist(),
            )
        stats["comparisons"] = cases
        relative = lower["both"] > (0.0 if name == "cold" or changing else -0.02)
        unique = (
            lower["matched"] > 0
            if name == "cold"
            else min(cases[n]["net"] for n in ("early", "matched")) >= 0
        )
        stats["relative"] = relative
        stats["specific"] = relative and unique
    for method in NAMES:
        bins = sum(
            (group[k]["total"][method] for k in ("empty", "forming", "five", "sixteen", "full")),
            Counter(),
        )
        all_steps = group["cold"]["total"][method] + group["ready"]["total"][method]
        require(
            bins == all_steps
            and all_steps["n"] == 40800
            and group["scored"]["total"][method]["n"] == 37200,
            "time partition",
        )
    require(
        group["ready"]["comparisons"]["cold"] == group["ready"]["comparisons"]["both"],
        "cold path changed post-start baseline",
    )


def verdict(groups):
    report = {}
    for case in CASES:
        rows = {k: v for k, v in groups.items() if k.startswith(case + "/")}
        require(len(rows) == 8, "coverage")
        results = {
            segment: {
                gate: sum(v[segment][gate] for v in rows.values()) for gate in ("relative", "specific")
            }
            for segment in ("ready", "scored")
        }
        if case in ("even", "late"):
            rows = {k: v for k, v in rows.items() if k.endswith("/fixed")}
            results["cold"] = {
                gate: sum(v["cold"][gate] for v in rows.values()) for gate in ("relative", "specific")
            }
        report[case] = results
    return report


def evaluate(har, source):
    require(sha(PROTOCOL) == PLAN and sha(PARENT) == SOURCE, "protocol")
    parent = json.loads(PARENT.read_bytes())
    disjoint = ROOT / "research/evidence/disjoint.json"
    require(
        sha(disjoint) == parent["source"]
        and sha(har) == json.loads(disjoint.read_bytes())["har"]
        and sha(source) == parent["trace"],
        "immutable inputs",
    )
    groups = {}
    digest = hashlib.sha256()
    count = 0
    with source.open(encoding="ascii") as f:
        for key, cuts, people, targets in truths(har):
            for case in CASES:
                history = {}
                for world, target in zip(("fixed", "reversing"), targets, strict=True):
                    for past in ("fixed", "reversing"):
                        row = json.loads(next(f))
                        require(
                            (tuple(row["key"]), row["case"], row["world"], row["past"], row["cuts"])
                            == (key, case, world, past, cuts),
                            "sequence order",
                        )
                        outputs, available, mask, reports, lag = reconstruct(row)
                        if world == "fixed":
                            history[past] = (outputs, mask, reports)
                        else:
                            actions, questions, labels = history[past]
                            changed = np.flatnonzero(labels != reports)
                            until = lag + int(changed[0]) + 1 if changed.size else 680
                            require(
                                np.array_equal(mask, questions)
                                and np.array_equal(actions[:, :until], outputs[:, :until]),
                                "future feedback",
                            )
                        digest.update(np.packbits(outputs, axis=1).tobytes())
                        bucket = f"{case}/{key[0]}/{past}/{world}"
                        collect(
                            groups.setdefault(bucket, {}),
                            people,
                            outputs == target,
                            outputs != outputs[NAMES.index("both")],
                            available,
                        )
                        count += 1
            if count % 400 == 0:
                print("Verified exposures", count, flush=True)
        require(not f.read() and count == 2400 and len(groups) == 40, "stream coverage")
    for k, cell in groups.items():
        summarize(cell, k.endswith("/reversing"))
    summary = verdict(groups)
    print(summary)
    require(sha(PROTOCOL) == PLAN and sha(source) == parent["trace"], "input changed")
    return dict(
        protocol=PLAN,
        source=SOURCE,
        actions=digest.hexdigest(),
        order=list(NAMES),
        streams=count,
        summary=summary,
        groups=groups,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = evaluate(args.har, args.ledger)
    if args.output:
        with args.output.open("x", encoding="ascii", newline="\n") as f:
            json.dump(data, f, sort_keys=True, indent=2)
            f.write("\n")
    else:
        require(
            data == json.loads((ROOT / "research/evidence/availability.json").read_bytes()),
            "changed evidence",
        )
        print("Verified early and mature decisions")
