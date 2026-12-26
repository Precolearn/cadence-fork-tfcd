"""Audit successive sessions using independent event clocks and prefix sums."""

import argparse
import gzip
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path

import numpy as np
from check_correction_clock import estimate, rebuild, split
from check_validity import ROOT, require, sha

NAMES = "LCEHVARUGFM"
WORLDS = ("fixed", "all", "one", "minor")
COLUMNS = [
    "gain",
    "changes",
    "first",
    "first_gain",
    "session_low",
    "session_person_low",
    "lifetime_low",
    "lifetime_person_low",
    "closed_person",
    "monitored",
    "after_limit",
    "last_changes",
    "stopped",
    "last_gain",
    "first_wins",
    "first_losses",
]


def independent_inputs(har, folder):
    pools = split(har)
    artifact = ROOT / "research/evidence"
    prior = json.loads((artifact / "learned-correction-prior.json").read_bytes())
    require(
        [np.unique(c[2]).tolist() for c in pools] == prior["people"] and prior["har"] == sha(har),
        "groups",
    )
    require(
        sha(artifact / "learned-correction-prior.json")
        == "1d761414329571f817235d1438caa1863a3c33447e4f49b02b0e538b51411c97",
        "frozen prior",
    )
    source = folder / "episodes.gz"
    episodes = []
    digest = hashlib.sha256()
    seeds = []
    with gzip.open(source, "rb") as f:
        for r in [*range(64), *range(300, 428)]:
            seeds.append(2027920101 + 100 * r)
            worlds = []
            for tape in rebuild(pools, False, r):
                data = tape.tobytes()
                require(f.read(len(data)) == data, "paid observations")
                digest.update(data)
                worlds.append(tape.tolist())
            episodes.append(worlds)
        # The reader rejects surplus rows independently of the runner's digest.
        require(f.read(1) == b"", "suffix")
    plan = sha(ROOT / "research/PERSON_CHAIN_PROTOCOL.md")
    previous = artifact / "learned-correction.json"
    meta = dict(
        schema="tfcd.person-chain-inputs.v1",
        protocol=plan,
        parent=sha(previous),
        seeds=seeds,
        trace=digest.hexdigest(),
        archive=sha(source),
    )
    require(json.loads((folder / "episodes.json").read_bytes()) == meta, "seeds and receipt")
    return episodes, prior, meta


def permits(arm, prior, last, coin):
    wins, n = prior
    threshold = 4 * wins - 3 * n > 2
    past = last[-4:]
    majority = len(past) >= 2 and past.count(True) > past.count(False)
    return {
        "C": True,
        "L": True,
        "R": bool(coin),
        "E": majority,
        "H": threshold,
        "A": majority and threshold,
    }.get(arm, threshold or majority)


def audit(episodes, arm, priors, line, scene):
    source = {"U": 1, "G": 2}.get(arm, 0)
    prior = priors[source]
    total = [0] * 31
    trace = hashlib.sha256()
    sent = []
    first = []
    minima = [0] * 4
    observed = blocked = 0
    for j, session in enumerate(episodes):
        # Caller observes a reply after acting at t+4. Post its effects at t+5.
        incoming = {}
        history = []
        settled = Counter()
        asked = Counter()
        wins = Counter()
        recent = [[] for _ in total]
        outcomes = [0] * 31
        for tick in range(681):
            if tick in incoming:
                person, index, changed, good = incoming.pop(tick)
                recent[person].append(good)
                if changed:
                    history.append((index, int(good)))
                    for owner in (0, person):
                        settled[owner] += 2 * good - 1
                        wins[owner] += good
            if tick == 680:
                break
            row = session[tick]
            p, paid, coin, k = row[:4]
            if not paid:
                continue
            observed += int(total[p] + settled[p] == -1)
            if tick < 64:
                continue
            vote = row[4 + source]
            cell = row[7 + source]
            low = 2 * wins[0] - asked[0]
            own = 2 * wins[p] - asked[p]
            overall = total[0] + low
            person = total[p] + own
            _, _, a, b = estimate(prior, history, cell, arm)
            last = recent[p][-4:]
            why = next(
                i
                for i, rule in enumerate((k == vote, asked[0] >= 32, low < 0, own < 0, 2 * a <= b, True))
                if rule
            )
            if why == 5:
                if arm != "L" and min(overall, person) < 0:
                    why = 6
                    blocked += 1
                elif 0 in (own, person) and not permits(arm, prior[cell], last, coin):
                    why = 7
            action = vote if why == 5 else k
            sent.append(action)
            trace.update(
                struct.pack(
                    "<15i",
                    tick,
                    p,
                    k,
                    vote,
                    cell,
                    low,
                    own,
                    overall,
                    person,
                    len(last),
                    sum(last),
                    a,
                    b,
                    why,
                    action,
                )
            )
            if vote == k:
                continue
            require(row[-1] in (0, 1) and tick <= 675, "verifiable binary")
            good = vote == row[-1]
            incoming[tick + 5] = (p, cell, why == 5, good)
            if why == 5:
                value = 2 * good - 1
                if not asked[p]:
                    first.append(value)
                for owner in (0, p):
                    asked[owner] += 1
                    outcomes[owner] += value
                minima = [
                    min(a, b)
                    for a, b in zip(
                        minima,
                        (outcomes[0], outcomes[p], total[0] + outcomes[0], total[p] + outcomes[p]),
                        strict=True,
                    )
                ]
        require(
            not incoming and asked[0] <= 32 and [settled[i] for i in range(31)] == outcomes, "at boundary"
        )
        total = [x + y for x, y in zip(total, outcomes, strict=True)]
        trace.update(struct.pack("<4B31i", line, scene, ord(arm), j, *total))
    changes = sum(
        1
        for k, a in zip((v[3] for rows in episodes for v in rows[64:] if v[1]), sent, strict=True)
        if a != k
    )
    require(
        min(minima[:2]) >= -1 and (arm == "L" or min(minima) >= -1) and len(sent) == 8 * 184, "prefix"
    )
    row = [
        total[0],
        changes,
        len(first),
        sum(first),
        *minima,
        sum(v < 0 for v in total[1:]),
        observed,
        blocked,
        asked[0],
        int(total[0] < 0),
        outcomes[0],
        first.count(1),
        first.count(-1),
    ]
    return row, total, trace.digest(), sent


def report(cells, balances, ids):
    def aggregate(paths):
        return {
            name: [
                (min if 4 <= k <= 7 else sum)(col)
                for k, col in enumerate(zip(*(row[i] for row in paths), strict=True))
            ]
            for i, name in enumerate(NAMES)
        }

    overall = aggregate(cells)
    by = {s: aggregate(cells[i::4]) for i, s in enumerate(WORLDS)}
    owners = hashlib.sha256()
    person = {}
    delta = {}
    for batch in balances:
        for vector in batch:
            owners.update(struct.pack("<31i", *vector))
    for i, name in enumerate(NAMES):
        person[name] = [sum(x[i][p] for x in balances) for p in ids]
        gap = [x[4][0] - x[i][0] for x in cells]
        delta[name] = [sum(gap), sum(v > 0 for v in gap), gap.count(0), sum(v < 0 for v in gap), min(gap)]
    main = overall["V"]
    tests = dict(
        people=all(v >= 0 for v in person["V"]),
        safety=all(v >= -1 for v in main[4:8]),
        worlds=min(x["V"][0] for x in by.values()) >= 0,
        first=main[3] > overall["C"][3],
        retained=main[8] < overall["C"][8],
        gain=all(delta[k][0] > 0 for k in "CEHARUG"),
    )
    return dict(
        summary=overall,
        individual=person,
        worlds=by,
        paired=delta,
        rows=cells,
        owners=owners.hexdigest(),
        checks=tests,
        advance=all(tests.values()),
        learning=all(delta[k][0] > 0 and overall[k][1] <= main[1] for k in "FM"),
    )


def verify(har, folder, saved):
    episodes, params, meta = independent_inputs(har, folder)
    paths = []
    owners = []
    trace = hashlib.sha256()
    changed = 0
    for i in range(24):
        for j in range(4):
            history = [e[j] for e in episodes[i * 8 : i * 8 + 8]]
            results = [audit(history, a, params["counts"], i, j) for a in NAMES]
            paths.append([record[0] for record in results])
            owners.append([record[1] for record in results])
            for _, _, stamp, _ in results:
                trace.update(stamp)
            if i >= 8:
                changed += sum(x != y for x, y in zip(results[4][3], results[9][3], strict=True))
    ids = params["people"][2]
    record = dict(
        schema="tfcd.person-chain.v1",
        protocol=meta["protocol"],
        inputs=meta,
        arms=NAMES,
        fields=COLUMNS,
        people=ids,
        previous=report(paths[:32], owners[:32], ids),
        new=report(paths[32:], owners[32:], ids),
        trace=trace.hexdigest(),
    )
    require(json.loads(saved.read_bytes()) == record, "persons, actions and balances")
    require(sha(saved) == sha(ROOT / "research/evidence/person-chain.json"), "pinned result")
    print(
        "Verified 768 sessions,",
        len(paths) * len(NAMES) * 8 * 184,
        "decisions and 8,448 boundaries. New V/F output differences:",
        changed,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("har", "folder", "saved"):
        p.add_argument(name, type=Path)
    verify(**vars(p.parse_args()))
