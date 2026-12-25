"""Optimistic costs for a universal guarantee when the recipient's identity is unavailable."""

import argparse
import hashlib
import json
from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

import numpy as np
from fault_eval import demand
from identity_cost_eval import PARENT, PROTOCOL, ROOT, SOURCE
from settled_credit_scores import ARMS, EVIDENCE, IDENTIFIERS, read_part, stages

from tfcd.artifacts import digest, write


def activation(capacity):
    return list(accumulate(sorted((v for v in capacity if v), reverse=True), initial=0))


def charges(pairs):
    """Use every available late win before duplicating any earlier question."""
    demand(all(a >= 0 and b >= 0 for a, b in pairs), "capacity")
    total = sum(a + b for a, b in pairs)
    late = activation([b for _, b in pairs])
    started = activation([a for a, b in pairs if b])
    new = activation([a for a, b in pairs if not b])
    solo = activation([a + b for a, b in pairs])

    def expense(k, mirrored=True):
        demand(k >= 0, "target")
        if k > total:
            return None
        if not mirrored:
            return 2 * k + bisect_left(solo, k)
        extra = k - late[-1]
        if extra <= 0:
            return 2 * k + bisect_left(late, k)
        # Starting an early block with a later win needs one additional reserve.
        # A previously inactive pair needs one reserve on each side.
        best = min(
            i + 2 * bisect_left(new, max(0, extra - q))
            for i, q in enumerate(started)
            if extra - q <= new[-1]
        )
        return 2 * k + len(late) - 1 + 2 * extra + best

    return expense


def ceiling(total, expense, budget):
    demand(budget >= 0, "fees")
    low, high = 0, total + 1
    while high - low > 1:
        mid = (low + high) // 2
        if expense(mid) <= budget:
            low = mid
        else:
            high = mid
    return low


def relax(pairs, target, budget):
    fee = charges(pairs)
    early = sum(a for a, _ in pairs)
    late = sum(b for _, b in pairs)
    best = ceiling(early + late, fee, budget)
    return dict(
        early=early,
        late=late,
        forced=max(0, target - late),
        solo=fee(target, False),
        lower=fee(target),
        maximum=best,
        fee=fee(best),
        next_fee=fee(best + 1),
        excluded=best < target,
    )


@lru_cache(maxsize=50000)
def cut(side, rep, model):
    rand = np.random.default_rng([25122641, side, rep, model])
    rand.integers(160, 241)
    return int(rand.integers(420, 501))


def inspect(rows, origin, first):
    demand(len(rows) > 0 and origin % 24 == 0, "input")
    early = [[], []]
    paired = defaultdict(lambda: [[0, 0], [0, 0]])
    gain = won = 0
    for item in rows:
        _, side, short, model, initial, world, _, hi, lo, _, y, a, h, c, m, k, _, _, direction = map(
            int, item
        )
        rep = short + origin
        demand(
            first <= rep < first + 24
            and side <= 1
            and model < 20
            and initial <= 1
            and world < 4
            and h != c,
            "draw",
        )
        if world < 2:
            continue
        step = 256 * hi + lo
        index = side, rep, model, initial
        last = step >= cut(side, rep, model)
        if not last:
            early[world - 2].append(bytes(item[1:5]) + bytes(item[6:]))
        if world != 3:
            continue
        gain += 1 if c == y else -1
        if c != y:
            continue
        won += 1
        key = int(a == c) + 2 * (m == c) + 4 * (k == c) + 8 * (direction > 8)
        paired[index][0][int(last)] += 1
        if key in IDENTIFIERS:
            paired[index][1][int(last)] += 1
    demand(early[0] == early[1], "different visible prefix")
    target = max(0, gain)
    profiles = {}
    for index, name in enumerate(("all", "admitted")):
        values = [b[index] for b in paired.values()]
        profiles[name] = relax(values, target, len(rows))
    demand(profiles["all"]["early"] + profiles["all"]["late"] == won, "account")
    return dict(
        draws=[first, first + 23],
        events=len(rows),
        required=gain,
        paired=len(early[0]),
        matched=hashlib.sha256(b"".join(early[0])).hexdigest(),
        **profiles,
    )


def blocks(rows, start, origin=0):
    for arm, name in enumerate(ARMS):
        batch = rows[rows[:, 0] == arm]
        for n in range(start, start + len(set((batch[:, 2].astype(int) + origin - 9) // 24))):
            keep = (batch[:, 2].astype(int) + origin - 9) // 24 == n
            yield name, n, inspect(batch[keep], origin, n * 24 + 9)


def score(previous, wear, folder):
    demand(len(previous) == 8, "input history")
    prior = EVIDENCE / "borrow-credit.json"
    wrist = EVIDENCE / "wear-transfer.json"
    demand(
        digest(prior) == PARENT and digest(ROOT / "research/IDENTITY_COST_PROTOCOL.md") == PROTOCOL,
        "plan",
    )
    saved = json.loads(prior.read_bytes())
    predecessor = EVIDENCE / "settled-credit.json"
    demand(digest(predecessor) == saved["prior"], "previous ledger")
    first = stages(*previous[:6])
    second = read_part(previous[6], json.loads(predecessor.read_bytes())["trace"])
    third = read_part(previous[7], saved["trace"])
    upcoming = json.loads((folder / "trace.json").read_bytes())
    design = dict(protocol=PROTOCOL, prior=PARENT, har=SOURCE, draws=[[297, 320], [321, 344]], origin=288)
    demand(
        upcoming["selection"] == json.loads((folder / "selection.json").read_bytes()) == design
        and upcoming["streams"] == 30720
        and upcoming["ticks"] == 20889600,
        "reserved draws",
    )
    fresh = read_part(folder / "opportunities.bin.gz", upcoming)
    outcomes = {k: [] for k in ARMS}
    for rows, start, origin in ((first, 0, 0), (second, 8, 0), (third, 10, 240), (fresh, 12, 288)):
        for arm, n, summary in blocks(rows, start, origin):
            demand(n == len(outcomes[arm]), "draw sequence")
            if n < 12:
                before = saved["layouts"][arm][n]
                demand(all(summary[k] == before[k] for k in ("events", "required")), "historical targets")
            outcomes[arm].append(summary)
            print("Assigned", arm, n, summary["all"]["lower"], summary["events"], flush=True)
    demand(all(len(v) == 14 for v in outcomes.values()), "block count")
    devices = {}
    metadata = json.loads(wrist.read_bytes())
    for key, info in metadata["trace"]["devices"].items():
        rows = read_part(wear / (key + ".bin.gz"), info)
        devices[key] = {}
        for arm, index, summary in blocks(rows, 0):
            before = metadata["devices"][key][arm]["comparison"]
            demand(
                index == 0 and all(before[j] == summary[j] for j in ("events", "required")),
                "device targets",
            )
            devices[key][arm] = summary
    excluded = any(v["all"]["excluded"] for v in outcomes["dual64"][12:])
    return dict(
        schema="tfcd.identity-cost.v1",
        protocol=PROTOCOL,
        trace=upcoming,
        prior=PARENT,
        wear=digest(wrist),
        layouts=outcomes,
        devices=devices,
        excluded_in_holdout=excluded,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path, nargs=8)
    parser.add_argument("wear", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    write(args.folder / "identity-cost.json", score(**vars(args)))
