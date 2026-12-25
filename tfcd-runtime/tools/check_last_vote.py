"""Reconstruct path values, optimize profit at each budget and search for cheaper trees."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import numpy as np
from check_paired_receipt import split_rows
from check_qualified_check import alternatives, offers
from check_query_cost import prepare
from check_validity import ROOT, require, sha


def decision_tree(goal):
    # On a clean all-favorable truth every opportunity must be used.
    # Counts of old receipts ordered as none, +, ++, -, +-. The current one is separate.
    @cache
    def solve(old, current, exposed):
        if sum(old) == goal:
            return 0
        data = list(old)
        data[current] += 1
        outcomes = []
        # The only negative can be a true negative. With no contradiction a
        # positive elsewhere could then be false. A conflict consumes the fault.
        secure = data[2] + data[1] - int(data[1] > 0 and not exposed)
        if 2 * secure >= sum(data):
            outcomes.append(solve(tuple(data), 0, exposed))
        for k in (0, 1, 3, 4):
            if k == 1 and exposed:
                continue
            for present in (True, False):
                if present:
                    if current != k:
                        continue
                elif not old[k]:
                    continue
                # An all-favorable truth permits at most one '-'.
                nxt = [(1, 2, 2, 4, 2)[k]]
                if not (exposed or data[3]):
                    nxt.append(3 if k == 0 else 4)
                branch = []
                for t in nxt:
                    updated = list(old)
                    if not present:
                        updated[k] -= 1
                        updated[t] += 1
                    branch.append(solve(tuple(updated), t if present else current, exposed or t == 4))
                outcomes.append(1 + max(branch))
        return min(outcomes) if outcomes else 2**24

    return solve((0, 0, 0, 0, 0), 0, False)


def bill(k, clean=False):
    if k <= 0:
        return 0
    return (2 if k < 3 else 2 + (k + 1) // 2) + int(not clean)


def replay(size, word, fault):
    # Return the trace length and minimum prefix amount after a run of this length.
    ballots = []

    def query(i):
        ballots.append(i)
        return int(bool(word >> i & 1) != (len(ballots) == fault))

    uncertain = True
    worst = points = 0
    for i in range(size):
        if i == 0:
            score = sum(query(i) for _ in range(2))
            if score == 1:
                uncertain = False
                score += query(i)
            if score < 2:
                break
        elif size >= 3 and 2 * i <= size + 1 and not query(i):
            if not uncertain or not query(i):
                break
            uncertain = False
        points += 1 if word >> i & 1 else -1
        worst = min(worst, points)
    require(worst >= 0, "unsafe fallback")
    return len(ballots), points


def exhaustive(g):
    samples = charges = peak = 0
    floor = g
    maximum = 2**g - 1
    for word in range(maximum + 1):
        nominal, _ = replay(g, word, -1)
        for shift in range(nominal + 1):
            cost, gain = replay(g, word, shift)
            charges += cost
            samples += 1
            peak = max(peak, cost)
            if word == maximum:
                floor = min(floor, gain)
    require(peak == bill(g) == decision_tree(g) and floor == g, "tree")
    return [g, bill(g, True), peak, floor, samples, charges]


def optimum(routes, goal, cap, mode):
    """For every spend limit maximize gains, reversing the axes of the score table."""
    require(mode in ("clean", "alone", "one") and goal >= 0 and cap >= 0, "domain")
    clean = mode == "clean"
    n = sum(a + b for a, b in routes)
    last = 6 * n
    best = np.zeros(last + 1, dtype=np.int32)
    active = 0
    for a, b in routes:
        upper = active + bill(a + b, clean) + (bill(a, clean) if mode != "alone" else 0)
        nxt = best[: upper + 1].copy()
        for amount in range(1, a + b + 1):
            spend = bill(amount, clean) + (bill(amount - b, clean) if mode != "alone" else 0)
            np.maximum(nxt[spend:], best[: upper + 1 - spend] + amount, out=nxt[spend:])
        active = upper
        best[: upper + 1] = nxt
        best[upper + 1 :] = nxt[-1]
    require(int(best[-1]) == n and (np.diff(best) >= 0).all(), "allocation")
    needed = int(np.searchsorted(best, goal)) if goal <= n else None
    return dict(limit=n, needed=needed, possible=int(best[min(cap, last)]))


def reconstruct(rows, meta, previous):
    offset = meta["origin"]
    ids = range(meta["draws"][0] - offset, meta["draws"][1] - offset + 1)
    grouped = defaultdict(list)
    goal = 0
    for raw, item in zip(rows, prepare(rows, draws=ids), strict=True):
        code = raw[1:6]
        when = int.from_bytes(raw[7:9], "big")
        require(raw[9] <= meta["population"], "person")
        grouped[code].append((item[0], (when, item[4]), *item[1:]))
        if code[-1] == 3:
            goal += item[5]
    cases = {"all": [], "started": []}
    joint = defaultdict(dict)
    normal = extra = 0
    for code, events in grouped.items():
        side, index, model, _, world = code
        events.sort(key=lambda e: e[1][0])
        require(len({e[1][0] for e in events}) == len(events), "repeated")
        first = tuple((e[0], e[6] > 0) for e in offers(events, "first"))
        if first:
            charges = [sum(p for _, p in branch) for branch in alternatives("first", first)]
            normal += charges[0]
            extra = max(extra, max(charges) - charges[0])
        if world < 2:
            continue
        rng = np.random.default_rng([25122641, side, index + offset, model])
        rng.integers(160, 241)
        cut = int(rng.integers(420, 501))
        chosen = list(offers(events, "started"))
        for e in events:
            if e[1][0] < cut:
                joint[code[:-1], e[1][0]][world] = e[:3], e[5:7], e in chosen
        if world == 3:
            for key, offers_here in (("all", events), ("started", chosen)):
                wins = [e[1][0] for e in offers_here if e[6] > 0]
                if wins:
                    before = sum(t < cut for t in wins)
                    cases[key].append((before, len(wins) - before))
    require(all(set(p) == {2, 3} and p[2] == p[3] for p in joint.values()), "paired history")
    require(
        previous["required"] == goal
        and previous["events"] == len(rows)
        and previous["first"] == normal + extra,
        "source totals",
    )
    cap = min(len(rows), (normal + extra) * 9 // 10)
    sets = {}
    for tag, routes in cases.items():
        hist = [[a, b, c] for (a, b), c in sorted(Counter(routes).items())]
        sets[tag] = dict(
            hist=hist, **{m: optimum(routes, goal, cap, m) for m in ("clean", "one", "alone")}
        )
    return dict(goal=goal, cap=cap, mirrored=len(joint), sets=sets)


def verify(folders, report):
    ev = ROOT / "research/evidence"
    saved = json.loads(report.read_bytes())
    parent = ev / "veto-memory.json"
    old = json.loads(parent.read_bytes())["panels"]
    panels = {}
    for folder, name in zip(
        folders, ("qualified-check", "paired-replay", "personal-limit", "veto-memory"), strict=True
    ):
        trace = json.loads((folder / "trace.json").read_bytes())
        require(trace == json.loads((ev / (name + ".json")).read_bytes())["trace"], "source")
        for tag, info in trace["trials"].items():
            require(tag not in panels, "overlap")
            with gzip.open(folder / (tag + ".bin.gz")) as f:
                raw = f.read(info["events"] * 19 + 1)
            require(
                len(raw) == info["events"] * 19 and hashlib.sha256(raw).hexdigest() == info["disputes"],
                "trace",
            )
            panel = {arm: reconstruct(records, info, old[tag][arm]) for arm, records in split_rows(raw)}
            require(panel == saved["panels"][tag], "allocation " + tag)
            panels[tag] = panel
            print(tag, flush=True)
    require(
        len(panels) == 31
        and set(panels) == set(old)
        and saved
        == dict(
            schema="tfcd.last-vote.v1",
            protocol=sha(ev.parent / "LAST_VOTE_PROTOCOL.md"),
            earlier=sha(ev / "owner-balance.json"),
            parent=sha(parent),
            paths=[exhaustive(i) for i in range(13)],
            panels=panels,
        ),
        "study",
    )
    print("Verified 62 paired price tables, 13 optimal decision trees and all witness branches.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs=4, type=Path)
    p.add_argument("report", type=Path)
    verify(**vars(p.parse_args()))
