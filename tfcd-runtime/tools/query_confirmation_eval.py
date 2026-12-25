"""Price one-sided confirmation of a proposed departure from the local answer."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fault_eval import demand
from query_tolerance_eval import (
    ARMS,
    BUDGETS,
    EVIDENCE,
    ROOT,
    Batch,
    examine,
    extract,
    impacts,
    minimize,
    prior_rows,
    separate,
)

from tfcd.artifacts import digest, write

PLAN = "7d31876f1e5729cfd9d6074ea527268927229b8bce80b300afea4305538ee384"
SOURCE = "39de74d495eeb2f67e0b334554842211650c3b5bb84f6753e5983ee82473d6ed"
VARIANTS = {"confirm": (0, 1, 2), "no_direct": (0, 2), "majority": (0, 1, 2)}
LIMITS = ("single", "stream")


def costed(base, mechanism):
    demand(mechanism in VARIANTS, "confirmation scheme")
    matrix, prices, threshold, info = base.parts
    won = info["delta"] > 0
    if mechanism == "majority":
        actual = 2 * prices
        terms = [[] for _ in base.terms]
    else:
        actual = prices + np.bincount(info["key"][won], minlength=16)
        terms = [[e for e in row if won[e[1]]] for row in base.terms]
    return Batch(base.rows, (matrix, actual, threshold, info), terms)


def without_borrow(code):
    return sum(2 * 3**j for j in range(16) if (code // 3**j) % 3 == 2)


def fees(data, choices, mechanism):
    _, prices, _, info = data.parts
    first = choices[info["key"]] == 2
    second = first if mechanism == "majority" else first & (info["delta"] > 0)
    longer = first if mechanism == "majority" else first & ~second
    _, grp = np.unique(data.rows[:, 1:6], axis=0, return_inverse=True)
    count = np.bincount(grp, weights=first * 1 + second * 1).astype(int)
    extra = np.bincount(grp, weights=longer) > 0
    total = int(count.sum())
    demand(total == prices[choices == 2].sum(), "bill")
    return dict(
        votes=total,
        max_votes=[total, total + int(extra.any()), total + int(extra.sum())],
        peak=[int(count.max()), int((count + extra).max()), int((count + extra).max())],
    )


def outcome(data, code, mechanism):
    tags = np.array([code // 3**j % 3 for j in range(16)])
    demand(0 <= code < 3**16 and set(tags).issubset(VARIANTS[mechanism]), "unavailable action")
    info = data.parts[-1]
    take = tags[info["key"]]
    back = info["world"] == 3
    direct = (take == 1) & back
    screened = (take == 2) & back & (info["delta"] > 0)
    gain = int(info["delta"][direct].sum())
    views = {budget: examine(data, code, budget)[0] for budget in BUDGETS}
    current = views["clean"]
    demand(gain + int(screened.sum()) == current["gain"], "source accounting")
    keys = ("guaranteed", "cells", "protected", "minimum_person", "above", "passed")
    return dict(
        code=code,
        events=len(data.rows),
        queries=current["fees"],
        direct=int(direct.sum()),
        direct_gain=gain,
        screened_gain=int(screened.sum()),
        required=current["required"],
        risk={b: {k: v[k] for k in keys} for b, v in views.items()},
        **fees(data, tags, mechanism),
    )


def compressed(record, data, limit):
    """A paid-key subset recovers the complete deterministic list of adverse locations."""
    rules = []
    for stage, col, indices in record["cuts"]:
        part = data[stage]
        keys = part.parts[-1]["key"]
        mask = sum(1 << int(j) for j in set(keys[indices]))
        paid = (mask >> keys) & 1
        hits = impacts(part.terms[col], paid, limit)
        demand([i for i, _ in hits] == indices, "ambiguous query witness")
        proof = hashlib.sha256(np.asarray(indices, dtype="<u4").tobytes()).hexdigest()
        rules.append([stage, col, mask, len(indices), proof])
    return dict(best=record["best"], necessary=record["necessary"], masks=rules)


def choose(batches):
    plans = {}
    for name, allowed in VARIANTS.items():
        data = [costed(b, name) for b in batches]
        for limit in LIMITS:
            key = f"{name}/{limit}"
            record = minimize(data, limit, allowed)
            plans[key] = compressed(record, data, limit)
            print(key, record["best"], len(record["cuts"]), flush=True)
    return plans


def describe(batches, plans):
    study = {}
    for variant, trial in plans.items():
        name, assumed = variant.split("/")
        if trial["best"] is None:
            study[variant] = None
            continue
        bill, code = trial["best"]
        tables = [costed(b, name) for b in batches]
        scores = [outcome(d, code, name) for d in tables]
        demand(all(v["risk"][assumed]["passed"] for v in scores[:-1]), "fit failed")
        demand(sum(v["votes"] for v in scores[:-1]) == bill, "total bill")
        removed = None
        if name == "confirm":
            removed = [outcome(d, without_borrow(code), "no_direct") for d in tables]
            demand(
                all(x["max_votes"] == y["max_votes"] for x, y in zip(scores, removed, strict=True)),
                "unmatched",
            )
        last = scores[-1]
        met = (
            last["risk"][assumed]["passed"]
            and last["max_votes"][BUDGETS.index(assumed)] <= last["events"]
        )
        study[variant] = dict(scores=scores, no_direct=removed, passed=bool(met))
    return study


def history(old, mid, recent, last):
    info = EVIDENCE / "query-tolerance.json"
    demand(
        digest(ROOT / "research/QUERY_CONFIRMATION_PROTOCOL.md") == PLAN and digest(info) == SOURCE,
        "frozen inputs",
    )
    parent = json.loads(info.read_bytes())
    before, raw = prior_rows(old, mid, recent)
    demand(before["har"] == parent["har"], "study data")
    with gzip.open(last, "rb") as f:
        block = f.read(parent["events"] * 19 + 1)
    demand(
        len(block) == 19 * parent["events"] and hashlib.sha256(block).hexdigest() == parent["disputes"],
        "105-128",
    )
    return np.vstack([raw, np.frombuffer(block, "u1").reshape(-1, 19)]), parent["har"]


def run(old, mid, recent, last, har, out):
    rows, source = history(old, mid, recent, last)
    demand(digest(har) == source, "HAR")
    out.mkdir(parents=True, exist_ok=False)
    fit = {}
    for arm, key in enumerate(ARMS):
        print("Five stages", key, flush=True)
        fit[key] = choose(separate(rows, arm, range(5)))
    lock = dict(choices=fit, protocol=PLAN, prior=SOURCE)
    write(out / "selection.json", lock)
    print("Locked", digest(out / "selection.json"), flush=True)
    raw, trace = extract(har, out, range(129, 153))
    with (
        (out / "opportunities.bin.gz").open("xb") as stream,
        gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as f,
    ):
        f.write(raw)
    fresh = np.frombuffer(raw, "u1").reshape(-1, 19)
    demand(np.all((fresh[:, 2] >= 129) & (fresh[:, 2] <= 152)), "new stage")
    layouts = {}
    for arm, key in enumerate(ARMS):
        batches = separate(np.vstack([rows, fresh]), arm, range(6))
        comparisons = describe(batches, fit[key])
        print("New stage", key, flush=True)
        hindsight = choose(batches[-1:])
        primary = comparisons["confirm/single"]
        layouts[key] = dict(
            trials=comparisons, retrospective=hindsight, passed=bool(primary and primary["passed"])
        )
    write(
        out / "query-confirmation.json",
        dict(
            schema="tfcd.query-confirmation.v1",
            protocol=PLAN,
            prior=SOURCE,
            selection=lock,
            layouts=layouts,
            har=source,
            trace=trace,
            disputes=hashlib.sha256(raw).hexdigest(),
            events=len(fresh),
            streams=15360,
            ticks=10444800,
            passed=all(a["passed"] for a in layouts.values()),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for col in ("old", "mid", "recent", "last", "har", "out"):
        cli.add_argument(col, type=Path)
    run(**vars(cli.parse_args()))
