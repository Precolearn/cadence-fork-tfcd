"""Monitor the direction of a fixed reference and bound all single-receipt corruptions."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fault_eval import demand
from frozen_alarm_eval import ARMS, COPIES, GROUPS, PLAN, PRIOR, SIZE, R

from tfcd.artifacts import digest, write

START = 32
N = 120
LOTS = N - 1 - START
NEVER = N
CASES = ("fixed", "fault", "change")
REFERENCES = ("shared", "first48", "last48", "context")


def crossings(disagree):
    """A new stake starts at each receipt. Store the active sum in units of 2**(-m)."""
    demand(len(disagree) == LOTS and all(v in (0, 1) for v in disagree), "binary receipts")
    active = 0
    scale = 1
    first = [NEVER, NEVER]
    for offset, lost in enumerate(disagree, start=1):
        active = (active + scale) * (4 if lost else 1)
        scale *= 2
        t = START + offset
        if t < 40:
            continue
        value = active + (LOTS - offset) * scale
        if first[1] == NEVER and value >= 20 * LOTS * scale:
            first[1] = t
        if value >= 80 * LOTS * scale:
            first[0] = t
            break
    return tuple(first)


def orient(hits):
    index = int(np.abs(hits - START // 2).argmax())
    correct = int(hits[index])
    return index, 1 if correct >= 18 else (-1 if correct <= 14 else 0)


def clock(errors, index, direction):
    if not direction:
        return (NEVER, NEVER)
    return crossings((errors[START:-1, index] ^ (direction < 0)).tolist())


def extremes(errors):
    """A calibration error can select another column. A later error changes one multiplier."""
    early = errors[:START].astype(int)
    hits = START - early.sum(0)
    best, sign = orient(hits)
    initial = clock(errors, best, sign)
    trials = [initial]
    for index, direction in sorted({orient(hits + 2 * e - 1) for e in early}):
        trials.append(clock(errors, index, direction))
    if sign:
        for tick in range(START, N):
            changed = errors.copy()
            changed[tick, best] = not changed[tick, best]
            trials.append(clock(changed, best, sign))
    return sign, initial, tuple((min(x), max(x)) for x in zip(*trials, strict=True))


def flag(bank, labels, cut):
    demand(
        bank.shape[0] == N
        and bank.ndim == 2
        and bank.shape[1] > 0
        and labels.shape == (N,)
        and 40 <= cut <= 77
        and np.all(bank < 2)
        and np.all(labels < 2),
        "inputs",
    )
    errors = bank != labels[:, None]
    sign, fixed, a = extremes(errors)
    broken = errors.copy()
    broken[cut] = ~broken[cut]
    fault = clock(broken, *orient(START - errors[:START].sum(0)))
    changed = errors.copy()
    changed[cut:] = ~changed[cut:]
    alt, turn, b = extremes(changed)
    demand(alt == sign, "changed calibration")
    # Six clocks for each threshold. Time 120 denotes no warning before the final action.
    record = [cut, sign]
    for j in range(2):
        record.extend((fixed[j], fault[j], turn[j], a[j][0], b[j][0], b[j][1]))
    return record


def measure(rows):
    cut = np.array([r[0] for r in rows])
    output = {"n": len(rows), "unresolved": sum(r[1] == 0 for r in rows)}
    for start, name in ((2, "protected"), (8, "plain")):
        fixed, fault, turn, any_false, early, late = np.array([r[start : start + 6] for r in rows]).T
        timely = (turn > cut) & (turn <= cut + 42)
        sure = (early > cut) & (late <= cut + 42)
        output[name] = dict(
            fixed=int((fixed < NEVER).sum()),
            fault=int((fault < NEVER).sum()),
            timely=int(timely.sum()),
            possible_false=int((any_false < NEVER).sum()),
            always_timely=int(sure.sum()),
            early=int((early <= cut).sum()),
            late=int((late > cut + 42).sum()),
            max_delay=max((int(n) for n in (late - cut)[sure]), default=None),
            passed=bool(len(rows) == 80 and (any_false < NEVER).sum() <= 4 and sure.sum() >= 76),
        )
    return output


def decide(shared, local, direction, alarm, rule):
    demand(rule in ("hold", "retreat", "toggle") and direction in (-1, 0, 1), "action")
    t = np.arange(N)
    use = (t >= START) & (direction == 1)
    if rule != "hold":
        use &= t < alarm
    if rule == "toggle" and direction == -1:
        use |= t >= alarm
    return np.where(use, shared, local)


def moves(shared, actual, history, clocks):
    cut, sign = clocks[:2]
    out = []
    for w in range(3):
        y = actual.copy()
        if w == 2:
            y[cut:] ^= 1
        h, a = history[w].T
        hold, retreat, toggle = [
            decide(shared, h, sign, clocks[2 + w], name) for name in ("hold", "retreat", "toggle")
        ]
        scores = [p == y for p in (h, shared, a, hold, retreat, toggle)]
        span = slice(cut + 1, cut + 21)
        out.append(
            [int(hit.sum()) for hit in scores]
            + [
                int((scores[-1] & ~scores[0]).sum()),
                int((scores[0] & ~scores[-1]).sum()),
                int(scores[-1].sum() < scores[0].sum()),
                int(scores[0][span].sum()),
                int(scores[-1][span].sum()),
            ]
        )
    return out


def layout(records, block):
    clocks = {tag: {name: [] for name in REFERENCES} for tag in ("A", "B")}
    actions = {"A": [], "B": []}
    for offset, item in enumerate(records):
        g, i, k = map(int, item[:3])
        demand(g == block + offset // 20 and i == offset % 20 and 40 <= k <= 77, "order")
        y, shared, head, tail = item[3:483].reshape(4, N)
        probes = item[483:1443].reshape(N, 8)
        good = int((probes[0] != 255).sum())
        demand(good and np.all(probes[:, :good] < 2) and np.all(probes[:, good:] == 255), "bank")
        history = item[1443:].reshape(2, 3, N, 2)
        demand(np.all(history < 2), "live choices")
        options = (shared[:, None], head[:, None], tail[:, None], probes[:, :good])
        for initial, world in enumerate(("A", "B")):
            truth = y ^ initial
            for name, bank in zip(REFERENCES, options, strict=True):
                rec = flag(bank, truth, k)
                clocks[world][name].append(rec)
                if initial:
                    a = clocks["A"][name][-1]
                    demand(rec == [k, -a[1], *a[2:]], "binary reversal")
            actions[world].append(moves(shared, truth, history[initial], clocks[world]["shared"][-1]))
    choices = {}
    for world, points in actions.items():
        by_branch = np.sum(points, axis=0)
        checks = {}
        for j, case in enumerate(CASES):
            x = by_branch[j].tolist()
            demand(x[5] - x[0] == x[6] - x[7], "action accounting")
            checks[case] = dict(totals=x, passed=x[8] == 0 and (case != "change" or x[5] > x[0]))
        choices[world] = checks
    return dict(
        groups=[block, block + 3],
        alarms={name: measure(cases) for name, cases in clocks["A"].items()},
        routes=choices,
        receipts=hashlib.sha256(
            bytes(
                v
                for case in clocks.values()
                for rows in case.values()
                for entry in rows
                for v in [entry[0], entry[1] + 1, *entry[2:]]
            )
        ).hexdigest(),
        shared=clocks["A"]["shared"],
    )


def compute(folder):
    meta = json.loads((folder / "trace.json").read_bytes())
    expect = dict(
        protocol=PLAN,
        har=json.loads((R / "evidence/rank-repeat.json").read_bytes())["trace"]["har"],
        wisdm=json.loads((R / "evidence/window-identity.json").read_bytes())["trace"]["source"],
        prior=PRIOR,
        identity=COPIES,
    )
    demand(
        digest(R / "FROZEN_ALARM_PROTOCOL.md") == PLAN
        and digest(R / "evidence/rank-repeat.json") == PRIOR
        and digest(R / "evidence/window-identity.json") == COPIES,
        "protocol",
    )
    demand(
        meta["selection"] == expect == json.loads((folder / "selection.json").read_bytes())
        and meta["blocks"].keys() == GROUPS.keys(),
        "inputs",
    )
    panels = {}
    verdicts = {}
    no_harm = True
    for name, groups in GROUPS.items():
        total = 40 * len(groups)
        saved = meta["blocks"][name]
        with gzip.open(folder / (name + ".bin.gz")) as f:
            body = f.read(total * SIZE + 1)
        demand(
            len(body) == total * SIZE
            and hashlib.sha256(body).hexdigest() == saved["records"]
            and saved["paths"] == total * 6,
            "stream",
        )
        arms = np.frombuffer(body, "u1").reshape(2, -1, 80, SIZE)
        demand(np.array_equal(arms[0, :, :, :483], arms[1, :, :, :483]), "unpaired forecasts")
        panels[name] = {}
        for j, arm in enumerate(ARMS):
            summary = []
            for m, rows in enumerate(arms[j]):
                block = layout(rows, groups.start + 4 * m)
                if j:
                    paired = panels[name][ARMS[0]][m]
                    demand(block["shared"] == paired["shared"], "different alarm")
                no_harm &= all(v["passed"] for d in block["routes"].values() for v in d.values())
                summary.append(block)
                print(name, arm, block["groups"], block["alarms"]["shared"]["protected"], flush=True)
            panels[name][arm] = summary
        verdicts[name] = all(b["alarms"]["shared"]["protected"]["passed"] for b in panels[name][ARMS[0]])
    return dict(
        schema="tfcd.frozen-alarm.v1",
        protocol=PLAN,
        trace=meta,
        panels=panels,
        passed=dict(
            har=verdicts["har"], devices=verdicts["phone"] and verdicts["watch"], actions=no_harm
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    write(args.folder / "frozen-alarm.json", compute(args.folder))
