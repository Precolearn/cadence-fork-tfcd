"""Meter each paid recommendation against session, lifetime and individual credit."""

import argparse
import hashlib
import json
import struct
from collections import deque
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from learned_correction_book import Book
from learned_correction_eval import WORLDS
from person_chain_eval import PLAN, PREV, PRIOR, read

ARMS = "LCEHVARUGFM"
INDEX = ARMS.index("V")
FIELDS = [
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
ISSUE = struct.Struct("<15i")
SNAPSHOT = struct.Struct("<4B31i")


def encode(line, world, arm, part, balances):
    demand(0 <= line < 24 and 0 <= world < 4 and arm in ARMS and 0 <= part < 8, "identity")
    demand(len(balances) == 31 and balances[0] == sum(balances[1:]), "total")
    return SNAPSHOT.pack(line, world, ord(arm), part, *balances)


def restore(token, line, world, arm, part):
    raw = SNAPSHOT.unpack(token)
    demand(raw[:4] == (line, world, ord(arm), part), "wrong checkpoint")
    balances = list(raw[4:])
    demand(
        balances[0] == sum(balances[1:])
        and max(map(abs, balances)) <= 32 * (part + 1)
        and (arm == "L" or min(balances) >= -1),
        "invalid credit",
    )
    return balances


def guard(arm, critical, recent, prior, coin):
    if arm in "LC" or not critical:
        return True
    enough = len(recent) >= 2 and sum(recent) * 2 > len(recent)
    high = 4 * (1 + prior[0]) > 3 * (2 + prior[1])
    if arm == "A":
        return enough and high
    if arm == "H":
        return high
    if arm == "E":
        return enough
    if arm == "R":
        return bool(coin)
    return enough or high


def act(tape, carry, arm, priors, trace):
    kind = {"U": 1, "G": 2}.get(arm, 0)
    prior = priors[kind]
    state = Book(arm if arm in "FM" else "L", prior)
    recent = [deque(maxlen=4) for _ in carry]
    realized = [0] * len(carry)
    low = [0] * 4
    first = set()
    first_wins = monitored = blocked = 0

    def receipt(when, sent):
        p = tape[when][0]
        alternative = tape[when][4 + kind]
        success = sent == tape[when][-1]
        recent[p].append(int(success if sent == alternative else not success))
        return success

    for t, row in enumerate(tape):
        if not row[1]:
            continue
        state.mature(t, receipt)
        p = row[0]
        if carry[p] + state.credit[p] == -1:
            monitored += 1
        if t < 64:
            continue
        e = (t, p, row[2], row[3], row[4 + kind], row[7 + kind])
        d = state.preview(e)
        cumulative = carry[0] + d[8]
        own = d[9] - d[10]
        personal = carry[p] + own
        if d[-2] == 5:
            if arm != "L" and min(cumulative, personal) < 0:
                blocked += 1
                d[-2:] = [6, d[2]]
            elif not guard(arm, min(own, personal) == 0, recent[p], prior[d[4]], row[2]):
                d[-2:] = [7, d[2]]
        state.issue(d)
        trace.update(
            ISSUE.pack(
                t,
                p,
                d[2],
                d[3],
                d[4],
                d[8],
                own,
                cumulative,
                personal,
                len(recent[p]),
                sum(recent[p]),
                *d[-4:],
            )
        )
        if d[-1] == d[2]:
            continue
        win = int(d[-1] == row[-1])
        if p not in first:
            first.add(p)
            first_wins += win
        for i in (0, p):
            realized[i] += 2 * win - 1
        low = [
            min(x, y)
            for x, y in zip(
                low,
                [realized[0], realized[p], carry[0] + realized[0], carry[p] + realized[p]],
                strict=True,
            )
        ]
    state.mature(680, receipt)
    demand(not state.queue and not any(state.open) and realized == state.credit, "closed session")
    demand(min(low[:2]) >= -1 and (arm == "L" or min(low) >= -1) and state.spent <= 32, "safety")
    updated = [x + y for x, y in zip(carry, realized, strict=True)]
    return updated, [
        realized[0],
        state.spent,
        len(first),
        2 * first_wins - len(first),
        *low,
        sum(v < 0 for v in updated[1:]),
        monitored,
        blocked,
        state.spent,
        int(updated[0] < 0),
        realized[0],
        first_wins,
        len(first) - first_wins,
    ]


def chain(tapes, arm, params, line, world, reload):
    balances = [0] * 31
    trace = hashlib.sha256()
    steps = []
    for part, tape in enumerate(tapes):
        balances, row = act(tape, balances, arm, params, trace)
        sample = encode(line, world, arm, part, balances)
        trace.update(sample)
        if reload:
            balances = restore(sample, line, world, arm, part)
        steps.append(row)
    a = np.array(steps, int)
    counts = a.sum(0)
    counts[4:8] = a[:, 4:8].min(0)
    counts[[8, 11, 12, 13]] = a[-1, [8, 11, 12, 13]]
    return counts.tolist(), balances, trace.digest(), steps


def table(records):
    result = records.sum(0)
    result[:, 4:8] = records[:, :, 4:8].min(0)
    return {k: v.tolist() for k, v in zip(ARMS, result, strict=True)}


def report(raw, persons, ids):
    totals = table(raw)
    grouped = {w: table(raw[i::4]) for i, w in enumerate(WORLDS)}
    overall = persons.sum(0)[:, ids]
    per_person = {s: z.tolist() for s, z in zip(ARMS, overall, strict=True)}
    distinct = {}
    for i, arm in enumerate(ARMS):
        diff = raw[:, INDEX, 0] - raw[:, i, 0]
        distinct[arm] = [
            int(diff.sum()),
            int((diff > 0).sum()),
            int((diff == 0).sum()),
            int((diff < 0).sum()),
            int(diff.min()),
        ]
    v = totals["V"]
    checks = dict(
        safety=min(v[4:8]) >= -1,
        people=min(per_person["V"]) >= 0,
        worlds=all(g["V"][0] >= 0 for g in grouped.values()),
        gain=all(v[0] > totals[k][0] for k in "CEHARUG"),
        first=v[3] > totals["C"][3],
        retained=v[8] < totals["C"][8],
    )
    learning = all(v[0] > totals[k][0] and v[1] >= totals[k][1] for k in "FM")
    return dict(
        summary=totals,
        worlds=grouped,
        individual=per_person,
        paired=distinct,
        checks=checks,
        advance=all(checks.values()),
        learning=learning,
        rows=raw.tolist(),
        owners=hashlib.sha256(persons.astype("<i4").tobytes()).hexdigest(),
    )


def score(folder):
    data, prior, meta = read(folder)
    ids = json.loads(PRIOR.read_bytes())["people"][2]
    trace = hashlib.sha256()
    rows = []
    bank = []
    for line, variants in enumerate(data):
        for w, segment in enumerate(variants):
            tapes = segment.tolist()
            paths = []
            balances = []
            for arm in ARMS:
                result = chain(tapes, arm, prior, line, w, True)
                demand(result == chain(tapes, arm, prior, line, w, False), "restore")
                paths.append(result[0])
                balances.append(result[1])
                trace.update(result[2])
            rows.append(paths)
            bank.append(balances)
        if line % 4 == 3:
            print(line + 1, flush=True)
    old = report(np.asarray(rows[:32]), np.asarray(bank[:32]), ids)
    previous = json.loads(PREV.read_bytes())
    demand(
        old["individual"]["L"] == previous["person"]
        and old["summary"]["L"][:2] == previous["arms"]["L"][:2],
        "old scores",
    )
    return dict(
        schema="tfcd.person-chain.v1",
        protocol=PLAN,
        inputs=meta,
        arms=ARMS,
        fields=FIELDS,
        people=ids,
        previous=old,
        new=report(np.asarray(rows[32:]), np.asarray(bank[32:]), ids),
        trace=trace.hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    save(a.out, score(a.folder))
