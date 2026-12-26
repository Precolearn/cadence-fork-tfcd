"""Test whether a disjoint donor adds answers unavailable in a local two-arm policy."""

import argparse
import hashlib
import json
from pathlib import Path

import hard_eval as hard
import numpy as np
from check_context_lock import votes
from cohort_alarm_scores import GROUPS, WORLDS, draw, population, switch
from disagreement_route_scores import run
from fault_eval import demand, save
from issued_history_scores import PRIOR as FIRST
from issued_history_scores import TEST as NEXT
from live_context_eval import ROOT

from tfcd.artifacts import digest

PLAN = "e8cc6e89dd6b87ae34fee5416fdd2e43d6fa5131cd728d7a8f97cca57c06f815"
PARENT = "c7418fced6aad9cd5787562eceff4715b739e96d4fa66e90d538af5b370b56b3"
PRIOR = ROOT / "research/evidence/issued-history.json"
OLD = (*FIRST, *NEXT)
ADDED = tuple(2027260101 + 100 * i for i in range(6))
NAMES = ("S", "U", "D", "G", "P")
BASIC = ("H", "K", "R", "B", "S")
COLUMNS = ("free", "uncapped_low", "paid", "low", "changed", "stopped", "near", "away")
KINDS = ("both", "kept_K", "kept_R")
COUNTS = ("offered", "taken", "rescued", "harmed", "blocked")


def reference(pair, side, seed):
    x, y = pair[side][:2]
    z, other = pair[1 - side][:2]
    shuffled = np.random.default_rng([seed, 843, side]).permutation(other[:24])
    sets = (
        (z[:24], other[:24]),
        (x[24:48], y[24:48]),
        (x[:24], y[:24]),
        (z[:24], shuffled),
        (np.concatenate([z[:24], x[:24]]), np.r_[other[:24], y[:24]]),
    )
    return [hard.ridge_pred(hard.ridge_fit(rows, labels), x[60:]) for rows, labels in sets]


def route(challenger, home, truth):
    at = challenger != home
    wins = np.where(challenger[at] == truth[at], 1, -1)
    path, stats = run(wins.tolist(), "two")
    flags = np.zeros(len(at), dtype="u1")
    flags[at] = np.frombuffer(path, "u1")
    free = np.where(flags & 1, challenger, home)
    sent = np.where(flags & 2, challenger, home)
    reward = sent == truth
    rebuilt = np.where(reward, sent, 1 - sent)
    demand(np.array_equal(rebuilt, truth), "binary receipt")
    gain = reward.astype(np.int8) - (home == rebuilt).astype(np.int8)
    raw = (free == rebuilt).astype(np.int8) - (home == rebuilt).astype(np.int8)
    demand(stats[:2] == [int(gain.sum()), int(gain.cumsum().min(initial=0))], "transaction")
    return flags, free, sent, rebuilt, gain, raw


def outcome(challenger, b, k, r, y, near, stamp):
    flags, free, sent, reconstructed, delta, free_delta = route(challenger, b, y)
    for v in (challenger, flags, free, sent, reconstructed):
        stamp.update(v.astype("u1").tobytes())
    paths = (k == r, (k != r) & (k == b), (k != r) & (r == b))
    actual = sent != b
    counts = [
        [
            (mask & condition).sum().item()
            for condition in (challenger != b, actual, delta > 0, delta < 0, flags == 1)
        ]
        for mask in paths
    ]
    floor = int(delta.cumsum().min(initial=0))
    demand(floor >= -1 and sum(a[2] - a[3] for a in counts) == delta.sum(), "book")
    return [
        int(free_delta.sum()),
        int(free_delta.cumsum().min(initial=0)),
        int(delta.sum()),
        floor,
        int(actual.sum()),
        int(floor < 0),
        int(delta[near].sum()),
        int(delta[~near].sum()),
    ], counts


def evaluate(item, side, world, stamp):
    pair, cuts, advice = item
    x, base, ids, owners = pair[side]
    labels, _, _ = switch(ids, owners, cuts, base, world)
    (knn, _), (home, _) = votes(x, np.asarray(labels), x[:0], lengths=(48,))
    s, _, r, _, _ = advice
    h, k, y = (np.fromiter(map(int, v[60:]), dtype=np.int8) for v in (home, knn, labels))
    # B deliberately has no stop. Every outer guard is measured against B.
    local, b, _, _, _, _ = route(r, k, y)
    near = np.zeros(680, bool)
    if world != "fixed":
        for t in cuts:
            near[t : t + 42] = True
    for part in (ids[60:], y, h, k, r, local, b, near[60:]):
        stamp.update(bytes(map(int, part)))
    basics = [int((a == y).sum()) for a in (h, k, r, b, s)]
    records = [outcome(v, b, k, r, y, near[60:], stamp) for v in advice]
    return basics, *zip(*records, strict=True)


def panel(group, side, world):
    trace = hashlib.sha256()
    base, arms, cells = (
        np.asarray(d) for d in zip(*(evaluate(row, side, world, trace) for row in group), strict=True)
    )
    total = base.sum(0).tolist()
    details = cells.sum(0)
    stats = arms.sum(0)
    stats[:, [1, 3]] = arms[:, :, [1, 3]].min(0)
    gains = arms[:, :, 2]
    pairs = {}
    for j, other in enumerate(NAMES[1:], 1):
        delta = gains[:, 0] - gains[:, j]
        pairs[other] = [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())]
    final = total[3] + int(stats[0, 2])
    passes = bool(final >= max(total[0], total[1], total[3]) and stats[0, 3] >= -1 and stats[0, 4] > 0)
    better = bool(stats[0, 2] > max(stats[1:4, 2]))
    rescue = bool(details[0, 0, 2] > details[0, 0, 3])
    return dict(
        trace=trace.hexdigest(),
        base=total,
        totals=stats.tolist(),
        classes=details.tolist(),
        paths=gains.tolist(),
        paired=pairs,
        floor=passes,
        beats_controls=better,
        rescue=rescue,
        passed=passes and better and rescue,
    )


def score(har):
    demand(
        digest(ROOT / "research/TRIAD_ROUTE_PROTOCOL.md") == PLAN and digest(PRIOR) == PARENT, "source"
    )
    old = json.loads(PRIOR.read_bytes())
    demand(digest(har) == old["har"] and old["test"] == list(NEXT), "previous")
    groups = population(har)
    cells = {}
    seen = set()
    for start in (*OLD, *ADDED):
        packets = [draw(groups, start + i) for i in range(20)]
        for side, key in enumerate(GROUPS):
            batch = []
            for j, (pair, cuts) in enumerate(packets):
                x, y, ids, owners = pair[side]
                token = hashlib.sha256(x.tobytes() + bytes(map(int, y)) + bytes(ids)).hexdigest()
                demand(len(ids) == 680 and len(owners) == (21, 9)[side] and token not in seen, "distinct")
                seen.add(token)
                batch.append((pair, cuts, reference(pair, side, start + j)))
            for world in WORLDS:
                label = f"{start}/{key}/{world}"
                result = panel(batch, side, world)
                if start in OLD:
                    previous = old["cells"][label]
                    demand(result["base"][:2] == [previous["home"], previous["knn"]], "local totals")
                cells[label] = result
        print(start, flush=True)
    return dict(
        schema="tfcd.triad-route.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        added=list(ADDED),
        order=list(NAMES),
        basic=list(BASIC),
        fields=list(COLUMNS),
        kinds=list(KINDS),
        counts=list(COUNTS),
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    save(a.output, score(a.har))
