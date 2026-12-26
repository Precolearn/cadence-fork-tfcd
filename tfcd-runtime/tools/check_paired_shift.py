"""Rebuild the paired evidence from every possible suffix and count survivors separately."""

import argparse
import hashlib
import itertools
import json
import struct
from collections import Counter
from pathlib import Path

from check_validity import ROOT, require, sha

NAMES = "HWBCMPT"
THREE = {"fixed", "reverse", "stay_partial"}
WEIGHTS = [3**i for i in range(121)]


def events(history):
    """Return current capitals as numerators over 2**n, by explicit suffix length."""
    n = len(history)
    wins = 0
    largest = total = 0
    full = 1
    for t, value in enumerate(reversed(history), 1):
        wins += value
        full = WEIGHTS[wins] << (n - t)
        total += full
        largest = max(largest, full)
    return full, largest, total


def inspect(history, prior, remember, span):
    if not history:
        return (0, prior, 0, 0, 0, 0, 0)
    n = len(history)
    threshold = 100 << n
    answers = []
    for j, s in enumerate((history, [1 - i for i in history])):
        base, restart, blend = events(s)
        if base >= threshold:
            remember[j][0] = 1
        if blend + ((span - n) << n) >= span * threshold:
            remember[j][1] = 1
        answers.append(
            [
                remember[j][0],
                int(restart >= threshold),
                remember[j][1],
                int(base >= threshold),
                int(s[-3:] == [1, 1, 1]),
            ]
        )
    return (0, prior, *(u - v for u, v in zip(*answers, strict=True)))


def fair(length, block, reset):
    # Count surviving prefixes just before each observation. Branch only on fresh draws.
    alive = Counter({(0, 0, 0): 1})
    rolls = length // block
    waiting = 0
    for tick in range(length):
        size = (tick + block - 1) // block
        waiting += sum(alive.values()) << (rolls - size)
        nxt = Counter()
        for (wins, seen, held), n in alive.items():
            if reset and WEIGHTS[wins] < (1 << seen):
                wins = seen = 0
            for choice in (0, 1) if tick % block == 0 else (held,):
                if WEIGHTS[wins + choice] < (100 << (seen + 1)):
                    nxt[wins + choice, seen + 1, choice] += n
        alive = nxt
    return [1 << rolls, (1 << rolls) - sum(alive.values()), waiting]


def short(block):
    # Enumerate the sample space by expanding live histories, merging no labels.
    population = 1 << (16 // block)
    counts = [0] * 5
    for code in range(population):
        series = [(code >> (i // block)) & 1 for i in range(16)]
        keep = [False] * 5
        for orientation in (0, 1):
            wealth = []
            run = 0
            for i, x in enumerate(series, 1):
                run = (run + 1) if x == orientation else 0
                factor = 3 if x == orientation else 1
                wealth = [q * factor for q in [*wealth, 1 << (i - 1)]]
                bound = 100 << i
                keep[0] |= wealth[0] >= bound
                keep[1] |= max(wealth) >= bound
                keep[2] |= sum(wealth) + ((16 - i) << i) >= bound * 16
                keep[3] |= wealth[0] >= bound
                keep[4] |= run >= 3
        for j, b in enumerate(keep):
            counts[j] += int(b)
    return [population, *counts]


def replay(r, stamp):
    w = r["warm"]
    n = len(r["truth"]) - w
    history = []
    remember = [[0, 0], [0, 0]]
    choices = []
    times = []
    cloud = []
    bank = [0] * 7
    for t in range(w, w + n):
        a = r["candidate"][t]
        h = r["local"][t]
        before = r["route"]
        if a == h or r["forced"][t]:
            require(not before["use"][t], "disagreement only")
            continue
        flag = 0 if before["state"][t] < 2 else 1 if before["pick"][t] == a else -1
        forecast = inspect(history, flag, remember, n)
        proposal = [int(x > 0) for x in forecast]
        taken = [int(b >= 0 and k) for b, k in zip(bank, proposal, strict=True)]
        choices.append((*forecast, *proposal, *taken))
        times.append(t - w)
        success = int(a == r["reported"][t])
        history.append(success)
        cloud.append((t, a, forecast, proposal, taken, before["state"][t] == 2 and before["use"][t]))
        for j, do in enumerate(taken):
            if do:
                bank[j] += 2 * success - 1
    stamp.update(bytes([len(times), *times]))
    for row in choices:
        stamp.update(struct.pack("21b", *row))
    truth = r["truth"]

    def count(key):
        return sum(int(r[key][i] == truth[i]) for i in range(w, w + n))

    local = count("local")
    knn = count("knn48")
    original = count("native")
    record = []
    for index in (3, 4):
        table = []
        for j in range(7):
            reported = Counter(item[2][j] for item in cloud)
            gain = worst = helped = lost = prior = old = attempt = hit = 0
            for item in cloud:
                t, a = item[:2]
                y = truth[t]
                change = item[index][j]
                if change:
                    if a == y:
                        helped += 1
                    else:
                        lost += 1
                    gain += 1 if a == y else -1
                    worst = min(gain, worst)
                if item[5]:
                    prior += 1
                    action = a if change else r["local"][t]
                    old += int(action == y)
                    attempt += change
                    hit += int(change and a == y)
            table.append(
                [
                    n,
                    len(history),
                    reported[0],
                    reported[-1],
                    reported[1],
                    helped + lost,
                    helped,
                    lost,
                    local + gain,
                    knn,
                    original,
                    prior,
                    old,
                    attempt,
                    hit,
                    int(worst < -1),
                    worst,
                ]
            )
        record.append(table)
    delay = []
    for start, stop in itertools.pairwise([*r["changes"], len(truth)]):
        delay.append(
            [
                next((t - start + 1 for t, _, v, *_ in cloud if start <= t < stop and v[k]), 0)
                for k in range(7)
            ]
        )
    return record, delay


def combine(result, tag, record):
    if tag not in result:
        result[tag] = [[list(entry) for entry in group] for group in record]
        return
    for mode, group in enumerate(record):
        for j, row in enumerate(group):
            here = result[tag][mode][j]
            for k in range(16):
                here[k] += row[k]
            here[-1] = min(here[-1], row[-1])


def verify(path, saved):
    result = json.loads(saved.read_bytes())
    require(
        sha(path) == json.loads((ROOT / "research/evidence/witness-route.json").read_bytes())["trace"],
        "source archive",
    )
    require(
        result["protocol"] == sha(ROOT / "research/PAIRED_SHIFT_PROTOCOL.md")
        and result["source"] == sha(path),
        "input hashes",
    )
    counts = Counter()
    trace = hashlib.sha256()
    people = {}
    groups = {}
    survey = {}
    wait = {}
    with path.open("rb") as f:
        for line in f:
            r = json.loads(line)
            name = r["world"]
            key = f"{r['data']}/{r['arm']}/{name}"
            rows, delays = replay(r, trace)
            combine(groups, key, rows)
            counts[key] += 1
            if r["arm"] == "survey":
                combine(survey, name, rows)
                if name in THREE:
                    person = people.setdefault(f"{r['data']}/{r['person']}", [0] * 7)
                    for i, row in enumerate(rows[1]):
                        person[i] += row[6] - row[7]
                for col, side in zip(delays, ["first", "second"], strict=False):
                    tab = wait.setdefault(f"{name}/{side}", [[0] * 145 for _ in NAMES])
                    for k, value in enumerate(col):
                        tab[k][value] += 1
    require(trace.hexdigest() == result["trace"] and counts == result["counts"], "every decision")
    require(
        result["groups"] == groups
        and result["people"] == people
        and result["delays"] == wait
        and result["survey"] == survey,
        "paired totals and waiting times",
    )
    exact = {str(k): short(k) for k in (1, 2, 4, 8)}
    sides = {f"{n}/{k}/{arm}": fair(n, k, arm == "C") for arm in "BC" for k in (1, 4) for n in (72, 120)}
    require(result["neutral"] == dict(both=exact, one=sides), "null events")
    for k in (1, 2, 4, 8):
        for j, kind in enumerate(("B", "C")):
            require(2 * fair(16, k, kind == "C")[1] == exact[str(k)][j + 1], "short null symmetry")
    need = [sum(p[j] for p in people.values()) for j in range(7)]
    flags = dict(
        historical=all(
            a[12] * 4 >= a[11] * 3 for a in [survey[w][1][3] for w in ("reverse", "stay_partial")]
        ),
        groups=all(
            a[6] >= a[7] and a[8] >= a[9]
            for name, (_, table) in groups.items()
            if "/survey/" in name and name.split("/")[-1] in THREE
            for a in (table[3],)
        ),
        safety=not any(t[1][3][15] for t in groups.values()),
        people=not any(row[3] < 0 for row in people.values()),
        rivals=need[3] > max(x for k, x in enumerate(need) if k not in (0, 3)),
    )
    require(flags == result["checks"] and all(flags.values()) == result["advance"], "decision")
    require(sha(saved) == sha(ROOT / "research/evidence/paired-shift.json"), "pinned score")
    print(
        "Verified",
        sum(counts.values()),
        "paths,",
        sum(t[0][0][1] for t in groups.values()),
        "paired steps, 4 exact short controls and 8 first-passage laws.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("path", "saved"):
        p.add_argument(name, type=Path)
    verify(**vars(p.parse_args()))
