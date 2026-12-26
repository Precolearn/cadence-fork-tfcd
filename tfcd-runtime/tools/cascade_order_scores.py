"""Use an ordered fallback while retaining the realized one-step floor against H."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
import numpy as np
from check_context_lock import votes
from cohort_alarm_scores import GROUPS, WORLDS, draw, population, switch
from equal_origin_scores import FRESH, Delayed, add, costs, negatives, no_harm
from fault_eval import demand, save
from issue_replay import issue
from issued_history_scores import library
from live_context_eval import ROOT

from tfcd.artifacts import digest, fixture

PLAN = "1efd731458b80368a46338aa7e6af7ae9b41216b8a76b9cefc66cb743330cb29"
PARENT = "8b9a95541838ca08a1b530d3188cefb1afa9ace901276d13c6f9aad51549792a"
NEW = (2027012501, 2027012601, 2027012701)
ARMS = ("PR", "RP", "LR", "DR", "GR", "WR", "MR", "FR", "FG")
VERSUS = ("LR", "DR", "GR", "WR", "MR", "RP", "P")
FIELDS = (
    "both",
    "filter",
    "entered",
    "first",
    "first_loss",
    "handed",
    "stopped",
    "after",
    "unique",
    "trials",
    "below",
)


class Transfer:
    """Charge both differences only after receiving the answer. Never reset at a change."""

    def __init__(self):
        self.home = Counter()
        self.gap = Counter()
        self.tried = set()
        self.stats = Counter(dict.fromkeys(FIELDS, 0))
        self.pending = None

    def step(self, who, h, first, backup):
        demand(self.pending is None, "unsettled")
        lead = self.gap[who] >= 0
        a = first if lead else backup
        if self.home[who] < 0:
            a = h
        self.pending = (who, h, a, first, backup, lead)
        return a

    def settle(self, y):
        demand(self.pending is not None, "missing issue")
        who, h, a, first, backup, lead = self.pending
        self.pending = None
        if self.home[who] < 0:
            demand(a == h, "local lock")
            return
        if lead and first != backup:
            self.stats["trials"] += 1
            self.stats["unique"] += int(a != h)
            if who not in self.tried:
                self.tried.add(who)
                self.stats["first"] += 1
                self.stats["first_loss"] += int(a != y)
        if not lead:
            self.stats["after"] += int(a != first)
        self.home[who] += int(a == y) - int(h == y)
        self.gap[who] += int(a == y) - int(backup == y)
        self.stats["handed"] += int(lead and self.gap[who] < 0)
        self.stats["stopped"] += int(self.home[who] < 0)
        demand(min(self.home[who], self.gap[who]) >= -1, "charge")


class Cascade:
    def __init__(self, key, x, who, other, labels):
        self.key, self.x, self.who = key, x, who
        kind = {"RP": "P", "FR": "P", "FG": "G"}.get(key, key[0])
        self.r = Delayed("R", x, who, None, None)
        self.q = Delayed(kind, x, who, other, labels)
        self.cash = Transfer()
        self.enabled = False
        self.ref = []
        self.alt = []
        self.pending = None

    def authorize(self):
        pair = self.r.visible.ready and self.q.visible.ready
        qualifies = True
        if self.key in ("FR", "FG"):
            y = np.asarray(self.q.truth)
            query = self.x[24:48]
            local = hard.ridge_pred(hard.ridge_fit(self.x[:24], y[:24]), query)
            donor = hard.ridge_pred(self.q.beta, query)
            extra = int((donor == y[24:]).sum() - (local == y[24:]).sum())
            qualifies = extra >= 2 and self.q.visible.warm - self.r.visible.warm >= 2
        self.enabled = bool(pair and qualifies)
        self.cash.stats.update(dict(both=int(pair), filter=int(qualifies), entered=int(self.enabled)))

    def choose(self, t, d, h):
        demand(self.pending is None, "receipt")
        r = self.r.choose(t, d, h)
        q = self.q.choose(t, d, h)
        if t < 2:
            r = q = h
        if t == 84:
            self.authorize()
        answer = r
        if self.enabled:
            first, backup = (r, q) if self.key == "RP" else (q, r)
            answer = self.cash.step(self.who[t], h, first, backup)
        self.ref.append(r)
        self.alt.append(q)
        self.pending = answer
        return d if t < 2 else answer

    def receive(self, t, ok):
        demand(self.pending is not None and len(self.ref) == t + 1, "order")
        label = self.pending ^ int(not ok)
        self.r.receive(t, self.ref[t] == label)
        self.q.receive(t, self.alt[t] == label)
        if self.enabled:
            self.cash.settle(label)
        self.pending = None


def judge(methods, gaps, other, h, k):
    for m in methods.values():
        b = m["home"]
        a = m["receiver"]
        m["passed"] = bool(
            b["floor"] <= 1
            and b["net"] >= max(k - h, 0)
            and no_harm(b)
            and a["net"] > 0
            and no_harm(a)
            and m["counts"]["unique"] > 0
        )
    for row in (gaps, other):
        for col in row.values():
            col["better"] = col["net"] > 0 and no_harm(col)
    return methods["PR"]["passed"] and all(gaps[k]["better"] for k in VERSUS[:5])


def panel(lib, models, draws, side, world, start, prior):
    trace = hashlib.sha256()
    methods = {k: {c: Counter() for c in ("home", "receiver", "counts")} for k in ARMS}
    gaps = {k: Counter() for k in VERSUS}
    other = {k: Counter() for k in ("FG", "PR")}
    baseline = {k: Counter() for k in ("R", "P")}
    home = near = 0
    for i, (model, (streams, cuts)) in enumerate(zip(models, draws, strict=True)):
        x, base, who, order = streams[side]
        u, v, ids = streams[1 - side][:3]
        (g, w, m), _ = negatives(start + i, side, v[:24], ids[:24])
        labels = dict(P=v[:24], G=g, W=w, M=m)
        y, member, reg = switch(who, order, cuts, base, world)
        args = (y, who, member, [a and b for a, b in zip(member, reg, strict=True)], cuts)
        (knn, _), (fallback, _) = votes(x, np.array(y), x[:0], lengths=(48,))
        h = list(map(int, fallback))
        home += sum(h[t] == y[t] for t in range(84, 680))
        near += sum(int(knn[t]) == y[t] for t in range(84, 680))
        issued = {}
        for key, row in methods.items():
            kind = {"RP": "P", "FR": "P", "FG": "G"}.get(key, key[0])
            rule = Cascade(key, x, who, u[:24], labels.get(kind))
            act, _, original = issue(lib, model, x, y, rule, trace)
            demand(h == original and rule.r.truth == rule.q.truth == y[:48], "complement")
            if key == "PR":
                issued.update(R=rule.ref, P=rule.alt)
                for k in baseline:
                    add(baseline[k], costs(issued[k], h, *args))
            demand(rule.ref == issued["R"] and act[:84] == issued["P"][:84], "common prefix")
            if kind == "P":
                demand(rule.alt == issued["P"], "common pool")
            trace.update(bytes(rule.ref[84:]) + bytes(rule.alt[84:]))
            issued[key] = act
            a = costs(act, h, *args)
            b = costs(act, issued["R"], *args)
            demand(a["floor"] <= 1, "H prefix")
            add(row["home"], a)
            add(row["receiver"], b)
            row["counts"].update(rule.cash.stats)
            row["counts"]["below"] += int(b["floor"] > 1)
        for key in gaps:
            add(gaps[key], costs(issued["PR"], issued[key], *args))
        for key in other:
            add(other[key], costs(issued["FR"], issued[key], *args))
    if prior is not None:
        demand(
            home == prior["home"]
            and near == prior["knn"]
            and baseline["R"] == prior["compare"]["R"]
            and baseline["P"] == prior["compare"]["P"],
            "reference history",
        )
    strong = judge(methods, gaps, other, home, near)
    return dict(
        home=home,
        knn=near,
        baseline=baseline,
        methods=methods,
        versus=gaps,
        filtered=other,
        strong=strong,
        trace=trace.hexdigest(),
    )


def score(har):
    path = ROOT / "research/evidence/dual-floor.json"
    demand(
        digest(path) == PARENT and digest(ROOT / "research/CASCADE_ORDER_PROTOCOL.md") == PLAN, "study"
    )
    prior = json.loads(path.read_bytes())
    demand(digest(har) == prior["har"], "HAR")
    groups = population(har)
    models, _, _ = fixture()
    cells = {}
    with TemporaryDirectory() as folder:
        lib = library(Path(folder))
        for start in (*FRESH, *NEW):
            draws = [draw(groups, start + i) for i in range(20)]
            for side, tag in enumerate(GROUPS):
                for w in WORLDS:
                    key = f"{start}/{tag}/{w}"
                    row = panel(lib, models, draws, side, w, start, prior["cells"].get(key))
                    cells[key] = row
                    q = row["methods"]["PR"]
                    print(key, q["receiver"]["net"], q["passed"], row["strong"], flush=True)
    return dict(
        schema="tfcd.cascade-order.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        test=list(NEW),
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    opt = p.parse_args()
    save(opt.output, score(opt.har))
