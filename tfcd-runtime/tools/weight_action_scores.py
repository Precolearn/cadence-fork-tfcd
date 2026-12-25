"""Count action errors separately from discounted expert scores on frozen CH proposals."""

import argparse
import hashlib
import json
import math
from fractions import Fraction
from itertools import groupby
from pathlib import Path

import numpy as np
from fault_eval import demand
from qualified_check_scores import ARMS, ROOT, partition, read_part

from tfcd.artifacts import digest, write

PLAN = "b43089a6792ce852b18e0c1d1d89ebc9feed159178319898b6edd34eeb6afed6"
PRIOR = "18120790b877a9e8608f3bc9a26d7cd684d26ad23b25e9864caa8d762244da40"
LOG = "51dcccd4b8168463828d0a3ca0f46ae0871d02513d296eeab341dee9cc44b118"
WIRES = "efc9625b51a3d981b7564ba1ec4efe6001fe23d2815b449095be81d33986ff9f"
MODES = ("clock", "last", "owner", "event", "seven", "timeout", "ch", "local", "float")
COSTS = ("square_H", "square_CH", "random_H", "random_CH", "hard_H", "hard_CH")
WORLDS = ("fixed", "fault", "lasting", "return")
FIELDS = (
    "opportunities",
    "take",
    "correct",
    "gain",
    "low",
    "owner_low",
    "paths",
    "owner_paths",
    "negative_end",
)
THRESHOLD = 2 * math.log(2)


class Prior:
    """Public inputs are time and recipient. The response settles the last decision."""

    def __init__(self):
        self.time = None
        self.scores = [(0, 1)] * 4
        self.last = False
        self.people = {}
        self.open = None

    def propose(self, tick, person):
        demand(self.open is None and tick >= 0 and person > 0, "pending choice")
        gap = 0 if self.time is None else tick - self.time
        demand(self.time is None or gap > 0, "ordering")
        old = []
        for (n, d), (a, b, g) in zip(
            self.scores, ((9, 10, gap), (9, 10, 1), (7, 8, gap), (9, 10, gap)), strict=True
        ):
            old.append((n * a**g, d * b**g))
        if gap > 42:
            old[-1] = (0, 1)
        n, d = old[0]
        weight = 1.0 / (1.0 + math.exp(-0.5 * (n / d)))
        self.open = (tick, person, old)
        actions = (
            n > 0,
            self.last,
            self.people.get(person, False),
            old[1][0] > 0,
            old[2][0] > 0,
            old[3][0] > 0,
            True,
            False,
            weight > 0.5,
        )
        return actions, weight, gap

    def accept(self, choice, correct):
        demand(self.open is not None and choice in (0, 1) and correct in (0, 1), "settlement")
        self.time, person, old = self.open
        self.last = bool(choice) == bool(correct)
        self.people[person] = self.last
        sign = 1 if self.last else -1
        self.scores = [(n + sign * d, d) for n, d in old]
        self.open = None
        return int(self.last)


def path(events):
    prior = Prior()
    moves = []
    gaps = []
    balance = [[0.0] * 6 for _ in range(2)]
    peaks = [[0.0] * 6 for _ in range(2)]
    for t, person, real, reported in events:
        demand(real in (0, 1) and reported in (0, 1), "binary")
        act, p, gap = prior.propose(t, person)
        moves.append(act)
        gaps.append(gap)
        shown = prior.accept(act[0], act[0] == reported)
        demand(
            shown == reported and all(int(a == (a == reported)) == shown for a in act), "reconstruction"
        )
        decay = 0.9**gap
        for z, values, top in zip((shown, real), balance, peaks, strict=True):
            miss = abs(z - p)
            losses = (miss * miss, miss, int(act[0] != z))
            for k in range(6):
                baseline = z if k % 2 == 0 else 1 - z
                values[k] = values[k] * decay + (losses[k // 2] - baseline)
                top[k] = max(top[k], values[k])
    demand(max(peaks[0][:2]) <= THRESHOLD + 1e-12, "reported square bound")
    return moves, gaps, peaks


def counterexample(length, spacing):
    seq = [1 - j % 2 for j in range(length)]
    act, _, peaks = path([(i * spacing, 1, z, z) for i, z in enumerate(seq)])
    hits = [sum(row[k] == z for row, z in zip(act, seq, strict=True)) for k in range(len(MODES))]
    demand(hits[0] == 0, "alternation")
    return dict(wins=dict(zip(MODES, hits, strict=True)), micro=[round(x * 1e6) for x in peaks[0]])


def histories(raw, part, origin):
    visited = set()
    for key, indices in groupby(range(len(raw)), key=lambda i: bytes(raw[i, 1:6])):
        demand(key not in visited, "disjoint path")
        visited.add(key)
        side, rep, model, _, world = key
        rng = np.random.default_rng([25122641, side, rep + origin, model])
        wrong = int(rng.integers(160, 241))
        ids = list(indices)
        events = []
        for i in ids:
            t = int(raw[i, 7]) * 256 + int(raw[i, 8])
            person = int(part["p"][i])
            z = int(part["delta"][i] > 0)
            demand(60 <= t < 680 and int(raw[i, 10]) == int(raw[i, 12 + z]), "tick")
            events.append((t, person, z, z ^ int(world == 1 and t == wrong)))
        yield world, ids, events, path(events)


def performance(paths, part, population, required, mode):
    m = MODES.index(mode)
    cells = [0] * 160
    owners = [0] * population
    totals = [[0] * len(FIELDS) for _ in WORLDS]
    timing = [[0, 0, 0] for _ in range(3)]
    excess = 0
    signature = bytearray()
    for w, ids, events, (actions, _, _) in paths:
        info = totals[w]
        info[0] += len(ids)
        score = low = personal = 0
        individual = {}
        for idx, (_, person, z, _), act in zip(ids, events, actions, strict=True):
            signature.append(act[m])
            step = int(act[m]) * (2 * z - 1)
            if w == 3:
                row = timing[int(part["phase"][idx])]
                row[0] += 1
                row[1] += int(act[m])
                row[2] += step
            if not act[m]:
                continue
            info[1] += 1
            info[2] += z
            score += step
            individual[person] = individual.get(person, 0) + step
            low = min(low, score)
            personal = min(personal, individual[person])
            slot = 5 * int(part["group"][idx])
            cells[slot + w] += step
            if w == 3:
                owners[person - 1] += step
                excess += int(part["extra"][idx])
                if part["aligned"][idx]:
                    cells[slot + 4] += step
        info[3] += score
        info[4] = min(info[4], low)
        info[5] = min(info[5], personal)
        info[6] += int(low < 0)
        info[7] += int(personal < 0)
        info[8] += int(score < 0)
    good = sum(min(cells[j : j + 4]) >= 0 and cells[j + 4] > 0 for j in range(0, 160, 5))
    delta = Fraction(excess, part["unit"])
    ok = good == 32 and min(owners) >= 0 and totals[3][3] >= required and excess > 0
    return dict(
        worlds=dict(zip(WORLDS, totals, strict=True)),
        periods=timing,
        personal=owners,
        cells=cells,
        good=good,
        over=[delta.numerator, delta.denominator],
        score=ok,
        passed=ok and all(not r[7] and not r[6] for r in totals),
        moves=hashlib.sha256(signature).hexdigest(),
    )


def summarize(paths):
    result = {}
    for k, label in enumerate(("reported", "actual")):
        top = [p[3][2][k] for p in paths]
        result[label] = dict(
            micro=[round(max(a) * 1e6) for a in zip(*top, strict=True)],
            above=[sum(v > THRESHOLD for v in a) for a in zip(*top, strict=True)],
        )
    active = age = large = changed = float_ties = 0
    recent = []
    for _, _, events, (actions, gaps, _) in paths:
        if any(y != said for _, _, y, said in events):
            altered, _, _ = path([(t, p, y, y) for t, p, y, _ in events])
            active += 1
            changed += sum(row[0] != alt[0] for row, alt in zip(actions, altered, strict=True))
        for row, gap in zip(actions, gaps, strict=True):
            if row[0]:
                age = max(age, gap)
                large += int(gap > 42)
            if row[0] != row[-1]:
                float_ties += 1
                recent.append(gap)
    return dict(
        **result,
        oldest=age,
        after42=large,
        float_ties=float_ties,
        first_gap=min(recent, default=None),
        bad_report_paths=active,
        changed=changed,
    )


def score(qualified):
    base = ROOT / "research"
    ref = base / "evidence/qualified-check.json"
    demand(
        digest(ref) == LOG
        and digest(base / "WEIGHT_ACTION_PROTOCOL.md") == PLAN
        and digest(base / "evidence/reserve-model.json") == PRIOR
        and digest(base / "evidence/realized-reserve.json") == WIRES,
        "references",
    )
    info = json.loads(ref.read_bytes())
    demand(json.loads((qualified / "trace.json").read_bytes()) == info["trace"], "frozen")
    panels = {}
    for tag, meta in info["trace"]["trials"].items():
        data = read_part(qualified / (tag + ".bin.gz"), meta)
        panels[tag] = {}
        for j, arm in enumerate(ARMS):
            raw = data[data[:, 0] == j]
            _, _, goal, part = partition(raw)
            part["phase"] = raw[:, 6]
            required = int(goal[190])
            demand(
                required == info["trials"][tag][arm]["required"]
                and int(raw[:, 9].max()) <= meta["population"],
                "goal",
            )
            paths = list(histories(raw, part, meta["origin"]))
            methods = {
                name: performance(paths, part, meta["population"], required, name) for name in MODES
            }
            panels[tag][arm] = dict(
                paths=len(paths),
                events=len(raw),
                required=required,
                methods=methods,
                diagnostic=summarize(paths),
            )
            print(
                tag,
                arm,
                len(paths),
                len(raw),
                methods["clock"]["worlds"]["return"][3],
                required,
                flush=True,
            )
    return dict(
        schema="tfcd.weight-action.v1",
        protocol=PLAN,
        parent=PRIOR,
        log=LOG,
        wire=WIRES,
        primary="clock",
        fields=list(FIELDS),
        costs=list(COSTS),
        panels=panels,
        alternate=counterexample(42, 1),
        spaced=counterexample(4, 100),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("qualified", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    demand(not args.out.exists(), "output")
    write(args.out, score(args.qualified))
