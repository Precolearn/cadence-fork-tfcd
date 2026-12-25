"""Exercise selected-action confidence ledgers under fixed and then changing labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from fault_eval import demand

from tfcd.artifacts import digest, write

ROOT = Path(__file__).resolve().parents[1]
PLAN = "231f1ddac026b43f3721be72a1be2dd843e7570061cd2cb0dcb8edff2405fb19"
PARENT = "efc9625b51a3d981b7564ba1ec4efe6001fe23d2815b449095be81d33986ff9f"
BOUNDS = ("separate", "joint", "refresh")
RULES = (*BOUNDS, "local", "last")
WORLD = ("fixed", "lasting", "return", "fault")
TOL = 1e-10


class Ledger:
    """Deterministic observations with lambda = S = 1. Data from warm-up cannot be spent."""

    def __init__(self, features, rule, r, a):
        self.x = np.asarray(features, dtype=float)
        demand(self.x.ndim == 2 and len(self.x) == 2 and rule in BOUNDS, "rule")
        demand(r in (0, 1) and a in (0, 1), "initial")
        self.rule = rule
        self.discount = a / 20
        self.z = self.x - (1 - self.discount) * self.x[0]
        self.r = self.bank = r
        self.v = np.eye(self.x.shape[1])
        self.b = np.zeros(len(self.v))
        self.past = self.b.copy()

    def see(self, action, value):
        demand(action in (0, 1) and 0 <= value <= 1, "outcome")
        x = self.x[action]
        self.v += np.outer(x, x)
        self.b += x * value

    def margins(self):
        inv = np.linalg.inv(self.v)
        theta = inv @ self.b

        def width(rows):
            return np.sqrt(((rows @ inv) * rows).sum(axis=1))

        pay = self.z @ theta - width(self.z)
        sizes = width(self.x)
        if self.rule == "separate":
            pay[1] = self.z[1] @ theta - sizes[1] - (1 - self.discount) * sizes[0]
        pay[0] = self.discount * max(0, self.x[0] @ theta - sizes[0])
        carried = self.bank + pay
        if self.rule == "refresh":
            whole = self.z + self.past
            carried = np.maximum(carried, self.r + whole @ theta - width(whole))
        demand(np.isfinite(carried).all() and carried[0] >= -TOL, "local")
        return carried

    def next_action(self):
        prices = self.margins()
        action = int(prices[1] >= -TOL)
        self.bank = float(prices[action])
        self.past += self.z[action]
        return action


def first(features, rule, a):
    ledger = Ledger(features, rule, 0, a)
    for earlier in range(513):
        old = ledger.bank
        test = float(ledger.margins()[1])
        if test >= -TOL:
            return [earlier, round(old * 1_000_000), round(test * 1_000_000)]
        if earlier < 512:
            demand(ledger.next_action() == 0, "fallback")
            ledger.see(0, 0.25)
    return [None, round(ledger.bank * 1_000_000), None]


def target(world, t):
    demand(world in WORLD and 0 <= t < 240, "case")
    return int(t < 40 or world in ("fixed", "fault") or (world == "return" and t >= 100))


def play(rule, r, a, world):
    demand(rule in RULES and r in (0, 1) and a in (0, 1), "study")
    ledger = None
    if rule in BOUNDS:
        ledger = Ledger(np.eye(2), rule, r, a)
        for action in (0, 1):
            for _ in range(20):
                ledger.see(action, action)
    previous = 1
    choices, truth, claims, outcomes = [], [], [], []
    for t in range(240):
        picked = ledger.next_action() if ledger else previous if rule == "last" else 0
        choices.append(picked)
        if ledger:
            claims.append(ledger.bank)
        right = target(world, t)
        truth.append(right)
        reward = int(picked == right)
        seen = reward ^ int(world == "fault" and t == 40)
        outcomes.append(seen)
        previous = picked if seen else 1 - picked
        if ledger:
            ledger.see(picked, seen)
    return np.array(choices), np.array(truth), np.array(claims), np.array(outcomes)


def onset(flags):
    loc = np.flatnonzero(flags)
    return int(loc[0]) if len(loc) else None


def record(row, fixed, r, a):
    actions, wanted, claims, seen = row
    local = wanted == 0
    right = actions == wanted
    difference = np.cumsum(right.astype(int) - local)
    actual = 20 * (r + difference) + a * np.cumsum(local)
    data = dict(
        choices="".join(map(str, actions.tolist())),
        reports="".join(map(str, seen.tolist())),
        segments=[int(piece.sum()) for piece in np.split(actions, [40, 100])],
        changed=onset(actions != fixed),
        first_local_after_40=onset(actions[40:] == 0),
        first_shared_after_100=onset(actions[100:] == 1),
        wins=int(right.sum()),
        gain=int(difference[-1]),
        strict=onset(difference < 0),
        relative=onset(actual < 0),
        minimum=int(actual.min()),
        end=int(actual[-1]),
    )
    if len(claims):
        demand(len(claims) == 240 and claims.min() >= -TOL, "certificate")
        data.update(
            over=onset(20 * claims > actual + TOL), claims=[round(x * 1_000_000) for x in claims.tolist()]
        )
    return data


def report():
    root = ROOT / "research"
    demand(
        digest(root / "RESERVE_MODEL_PROTOCOL.md") == PLAN
        and digest(root / "evidence/realized-reserve.json") == PARENT,
        "reference",
    )
    study = {}
    for kind, features in (("line", [[1], [2]]), ("apart", np.eye(2))):
        study[kind] = {f"{a}-{rule}": first(features, rule, a) for a in (0, 1) for rule in BOUNDS}
    panels = {}
    for r in (0, 1):
        for a in (0, 1):
            panel = {}
            for rule in RULES:
                runs = {w: play(rule, r, a, w) for w in WORLD}
                panel[rule] = {w: record(v, runs["fixed"][0], r, a) for w, v in runs.items()}
                if rule in BOUNDS:
                    demand(panel[rule]["fixed"]["over"] is None, "stationary")
            panels[f"{r}-{a}"] = panel
    return dict(schema="tfcd.reserve-model.v1", protocol=PLAN, parent=PARENT, first=study, panels=panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    path = parser.parse_args().out
    demand(not path.exists(), "destination")
    data = report()
    write(path, data)
    print(json.dumps(data["first"]))
