"""Do previous shadow wins predict a safer first departure at matched entry counts and ranks?"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict, deque
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
from check_context_lock import votes
from fault_eval import demand, save
from issue_replay import issue
from issued_history_scores import library, run
from live_context_eval import ROOT, train_data
from live_proposal_scores import panel_input
from proposal_effect_scores import STARTS

from tfcd.artifacts import digest, fixture

PLAN = "b3d90821bfc9f5d27a22b3622fe37c186d4e569708441deb76efafd8b875ac85"
PARENT = "f940e1fe0268d879251e9b6c0db16350a1e5ecd5da57568541c46dac2c12e1de"
NEW = (2027011901, 2027012001, 2027012101)
ARMS = "AJWB"


def allowed(arm, past):
    if arm == "A":
        return True
    if not past:
        return False
    return arm == "J" or past[-1] == (1 if arm == "W" else -1)


class Start:
    def __init__(self, x, owners, arm):
        self.x = x
        self.people = owners
        self.arm = arm
        self.pending = None
        self.initial = []
        self.coef = None
        self.recent = deque(maxlen=24)
        self.hits = self.ones = 0
        self.opps = defaultdict(list)
        self.entry = {}
        self.credit = Counter()

    def choose(self, t, d, h):
        demand(self.pending is None, "missing receipt")
        offered = False
        a = None
        z = d
        who = self.people[t]
        if t >= 24:
            if t == 24:
                demand(len(self.initial) == 24, "incomplete fit")
                self.coef = hard.ridge_fit(self.x[:24], self.initial)
            a = int(self.x[t] @ self.coef[:4] + self.coef[4] >= 0.5)
            if t >= 60:
                z = h
                offered = self.hits >= 24 and 3 <= self.ones <= 33 and sum(self.recent) >= 2 and a != h
                if offered:
                    prior = self.opps[who]
                    if who not in self.entry and allowed(self.arm, prior):
                        self.entry[who] = len(prior) + 1
                    if who in self.entry and self.credit[who] >= 0:
                        z = a
        self.pending = t, who, a, h, h if t < 2 else z, offered
        return z

    def receive(self, t, ok):
        j, who, a, h, z, offered = self.pending
        demand(j == t and ok in (0, 1), "receipt order")
        self.pending = None
        y = z ^ int(not ok)
        if t < 24:
            self.initial.append(y)
            return
        value = 1 if a == y else -1
        if t < 60:
            self.hits += int(value > 0)
            self.ones += a
        self.recent.append(value)
        if offered:
            self.opps[who].append(value)
            if z != h:
                self.credit[who] += value
                demand(self.credit[who] >= -1, "overdraft")


def payoff(seq, k):
    net = 0
    for v in seq[k - 1 :]:
        net += v
        if net < 0:
            break
    return (int(seq[k - 1] < 0), net)


def matched(opps, slots):
    """Later slots use a subset of every earlier pool. A person can enter at most once."""
    count = len(opps)
    size = sum(slots.values())
    demand(all(opps.values()) and all(k >= 1 and s > 0 for k, s in slots.items()), "empty ranks")
    survival = {i: Fraction(1) for i in opps}
    used = 0
    expected = {k: [Fraction(), Fraction()] for k in ("U", "Q", "repeat")}
    if count:
        for seq in opps.values():
            for j, value in enumerate(payoff(seq, 1)):
                expected["U"][j] += Fraction(size * value, count)
    for k, n in sorted(slots.items(), reverse=True):
        pool = [i for i in opps if len(opps[i]) >= k]
        free = len(pool) - used
        demand(n <= free, "impossible assignment")
        demand(sum(survival[i] for i in pool) == free, "pool size")
        for i in pool:
            chance = survival[i] * Fraction(n, free)
            survival[i] -= chance
            for j, value in enumerate(payoff(opps[i], k)):
                expected["Q"][j] += chance * value
                expected["repeat"][j] += Fraction(n * value, len(pool))
        used += n
    demand(sum(survival.values()) == count - size, "participation")
    return {k: list(map(str, v)) for k, v in expected.items()}


def one(lib, model, x, y, ids, reverse, mark):
    original = run(lib, model, x, y, ids, None, "native", mark)
    (near, _), (local, _) = votes(x, y, x[:0], lengths=(48,))
    h = list(map(int, local))
    demand(h == [v[3] for v in original[1]], "local")
    home = sum(int(h[t] == y[t]) for t in range(60, 680))
    knn = sum(int(int(near[t]) == y[t]) for t in range(60, 680))
    methods = {}
    common = None
    for key in ARMS:
        p = Start(x, ids, key)
        z, _, actual = issue(lib, model, x, y, p, mark)
        demand(actual == h and original[0][:60] == z[:60] and p.pending is None, "settlement")
        demand(p.initial == y[:24].tolist(), "fit labels")
        if common is None:
            common = dict(p.opps)
        demand(common == p.opps, "different opportunities")
        net = Counter()
        worst = moves = during = 0
        for t in range(60, 680):
            if z[t] != h[t]:
                moves += 1
                delta = 1 if z[t] == y[t] else -1
                net[ids[t]] += delta
                worst = min(worst, net[ids[t]])
                if hard.rule_at(t, reverse):
                    during += delta
        demand(net == p.credit and set(net) == set(p.entry), "ledger")
        lost = sum(int(common[i][k - 1] < 0) for i, k in p.entry.items())
        methods[key] = dict(
            active=len(p.entry),
            first_loss=lost,
            first_win=len(p.entry) - lost,
            moves=moves,
            net=sum(net.values()),
            during=during,
            floor=-worst,
        )
        if key == "W":
            slots = Counter(p.entry.values())
            controls = matched(common, slots)
    demand(methods["A"]["active"] == len(common), "all")
    return dict(
        home=home,
        knn=knn,
        people=len(set(ids[60:])),
        eligible=len(common),
        offers=sum(map(len, common.values())),
        methods=methods,
        controls=controls,
        ranks=[list(v) for v in sorted(slots.items())],
    )


def evaluate(rows, mark):
    arms = {}
    for name in ARMS:
        parts = [r["methods"][name] for r in rows]
        z = Counter()
        for part in parts:
            z.update(part)
        z["floor"] = max(p["floor"] for p in parts)
        arms[name] = dict(z)
    control = {
        k: [str(sum(Fraction(r["controls"][k][j]) for r in rows)) for j in range(2)]
        for k in ("U", "Q", "repeat")
    }
    totals = {k: sum(r[k] for r in rows) for k in ("home", "knn", "people", "eligible", "offers")}
    a, w = arms["A"], arms["W"]
    action = bool(
        w["moves"]
        and w["floor"] <= 1
        and w["net"] >= max(0, totals["knn"] - totals["home"])
        and w["first_loss"] < a["first_loss"]
        and w["first_loss"] * a["active"] < a["first_loss"] * w["active"]
    )
    select = w["first_loss"] < Fraction(control["Q"][0]) and w["net"] > Fraction(control["Q"][1])
    return dict(
        **totals,
        methods=arms,
        controls=control,
        action=action,
        select=select,
        replace=action and select and w["net"] >= a["net"],
        trace=mark.hexdigest(),
        rows=rows,
    )


def score(har):
    prior = ROOT / "research/evidence/proposal-effect.json"
    demand(
        digest(prior) == PARENT and digest(ROOT / "research/START_TIMING_PROTOCOL.md") == PLAN, "protocol"
    )
    parent = json.loads(prior.read_bytes())
    demand(digest(har) == parent["har"], "har")
    models, raw, _ = fixture()
    group = train_data(har)
    cells = {}
    with TemporaryDirectory() as folder:
        lib = library(Path(folder))
        for start in (*STARTS, *NEW):
            for world, rev in hard.WORLDS:
                key = f"{start}/real/{world}"
                mark = hashlib.sha256()
                rows = [
                    one(lib, m, *panel_input(group, raw, "real", i, start, rev), rev, mark)
                    for i, m in enumerate(models)
                ]
                if start in STARTS:
                    for row, prior_row in zip(rows, parent["cells"][key]["rows"], strict=True):
                        a = row["methods"]["A"]
                        old = prior_row["arms"]["linear_all"]["values"]
                        demand(
                            [row["home"] + a["net"], a["moves"], a["first_loss"]]
                            == [old[0], old[1], old[4]],
                            "original arm",
                        )
                cells[key] = evaluate(rows, mark)
                print(key, cells[key]["action"], cells[key]["select"], cells[key]["replace"], flush=True)
    return dict(
        schema="tfcd.start-timing.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        test=list(NEW),
        units=["first_loss", "net"],
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.har))
