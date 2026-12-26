"""Issue a cross-person choice only if both realized prefix floors admit it."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_context_lock import votes
from cohort_alarm_scores import GROUPS, WORLDS, draw, population, switch
from equal_origin_scores import FRESH, OLD, Delayed, add, costs, no_harm
from fault_eval import demand, save
from issue_replay import issue
from issued_history_scores import library
from live_context_eval import ROOT

from tfcd.artifacts import digest, fixture

PLAN = "d6cc70b2927a76da1c2fc17b899794bd536dc0e768a00fa1b5f18179b54015f4"
PARENT = "1e28c7aeb0cee6cbbc11909d4e9023ad1b850f8b91c81e09cfb6a171b460700b"
ARMS = "STGB"
START = 84


def permits(mode, e, d, split, left, enabled):
    """R differs from P. The future bound excludes the current action."""
    demand(mode in ARMS and left >= 0 and e >= -1, "invalid ledger")
    demand(not split or (enabled and e >= 0), "inactive alternative")
    if mode == "G":
        return d >= 0 and e + d >= -int(split)
    if mode == "B":
        return d >= 0
    cap = left if enabled or mode == "T" else 0
    return d > 0 or (d == 0 and e + int(split) >= cap)


class Dual:
    def __init__(self, mode, x, who, other, labels):
        self.m = mode
        self.who = who
        self.r = Delayed("R", x, who, None, None)
        self.p = Delayed("P", x, who, other, labels)
        self.e = Counter()
        self.d = Counter()
        self.steps = []
        self.rescue = Counter()

    def choose(self, t, proposal, h):
        demand(len(self.steps) == t, "unsettled")
        r = self.r.choose(t, proposal, h)
        p = self.p.choose(t, proposal, h)
        person = self.who[t]
        if t < START:
            demand(p == r == proposal, "warm policy")
            if t < 2:
                r = p = h
            a = r
        else:
            e, d = self.e[person], self.d[person]
            active = self.r.visible.ready
            demand(self.r.visible.book[person] == e and (active or e == 0), "reference balance")
            a = p if p != r and permits(self.m, e, d, r != h, 679 - t, active) else r
            if self.m == "G" and (d < -1 + int(a != r) or e + d < -1 + int(a != h)):
                self.rescue["stuck"] += 1
        self.pending = (h, r, p, a)
        return a if t >= START else proposal

    def receive(self, t, ok):
        demand(self.pending is not None and t == len(self.steps), "unpaired receipt")
        h, r, p, a = self.pending
        self.pending = None
        y = a ^ int(not ok)
        self.r.receive(t, r == y)
        self.p.receive(t, p == y)
        if t >= START:
            person = self.who[t]
            self.e[person] += int(r == y) - int(h == y)
            self.d[person] += int(a == y) - int(r == y)
            if self.m != "G":
                demand(
                    self.d[person] >= -1
                    and self.d[person] + self.e[person] >= (-2 if self.m == "B" else -1),
                    "realized limit",
                )
        self.steps.append((h, r, p, a))


def episodes(policy, y):
    """These future classifications are calculated after the last receipt."""
    result = Counter(
        disabled=0,
        spent=0,
        active=0,
        early=0,
        shared=0,
        later=0,
        stuck=policy.rescue["stuck"],
        enabled_gain=0,
        disabled_gain=0,
        shared_gain=0,
        unsafe_h=0,
        unsafe_r=0,
    )
    changes = {}
    balance = Counter()
    for t, (h, r, _, a) in enumerate(policy.steps[START:], START):
        who = policy.who[t]
        if a != r:
            gain = 1 if a == y[t] else -1
            result["enabled_gain" if policy.r.visible.ready else "disabled_gain"] += gain
            if a != h:
                result["shared_gain"] += gain
            if who not in changes:
                changes[who] = t
                status = (
                    "disabled"
                    if not policy.r.visible.ready
                    else ("spent" if balance[who] == -1 else "active")
                )
                result[status] += 1
                if t <= 659:
                    result["early"] += 1
                    if a != h:
                        result["shared"] += 1
                        if any(
                            policy.who[u] == who and row[0] != row[1]
                            for u, row in enumerate(policy.steps[t + 1 :], t + 1)
                        ):
                            result["later"] += 1
        balance[who] += int(r == y[t]) - int(h == y[t])
    return result


def accepted(h, k, arm):
    home, ref, entry = arm["home"], arm["ref"], arm["entry"]
    return bool(
        home["floor"] <= 1
        and ref["floor"] <= 1
        and home["net"] >= max(0, k - h)
        and ref["net"] > 0
        and no_harm(home)
        and no_harm(ref)
        and entry["later"] > 0
    )


def panel(lib, models, draws, side, world, parent):
    mark = hashlib.sha256()
    scores = {key: dict(home=Counter(), ref=Counter(), entry=Counter()) for key in ARMS}
    compare = {k: Counter() for k in ("R", "P", "PR")}
    home = near = 0
    for model, (streams, cuts) in zip(models, draws, strict=True):
        x, base, who, order = streams[side]
        u, v = streams[1 - side][:2]
        y, member, reg = switch(who, order, cuts, base, world)
        args = (y, who, member, [a and b for a, b in zip(member, reg, strict=True)], cuts)
        (knn, _), (fallback, _) = votes(x, np.array(y), x[:0], lengths=(48,))
        h = list(map(int, fallback))
        home += sum(h[t] == y[t] for t in range(START, 680))
        near += sum(int(knn[t]) == y[t] for t in range(START, 680))
        common = None
        for key, group in scores.items():
            policy = Dual(key, x, who, u[:24], v[:24])
            act, _, local = issue(lib, model, x, y, policy, mark)
            hs, r, p, recorded = map(list, zip(*policy.steps, strict=True))
            demand(local == h == hs and act == recorded and policy.pending is None, "actual")
            demand(policy.p.truth == policy.r.truth == y[:48], "wrong target")
            if common is None:
                common = (r, p)
                for row, new, old in (("R", r, h), ("P", p, h), ("PR", p, r)):
                    add(compare[row], costs(new, old, *args))
            demand((r, p) == common, "virtual drift")
            mark.update(bytes(r[START:]) + bytes(p[START:]))
            events = episodes(policy, y)
            for label, baseline, log in (("home", h, "unsafe_h"), ("ref", r, "unsafe_r")):
                record = costs(act, baseline, *args)
                add(group[label], record)
                events[log] = int(record["floor"] > 1)
            group["entry"].update(events)
    demand((home, near) == (parent["home"], parent["knn"]), "old scores")
    for name, row in compare.items():
        target = parent["versus"]["PR"] if name == "PR" else parent["methods"][name]
        demand(all(target[col] == v for col, v in row.items()), "old source")
    for arm in scores.values():
        arm["passed"] = accepted(home, near, arm)
    return dict(home=home, knn=near, compare=compare, methods=scores, trace=mark.hexdigest())


def score(har):
    source = ROOT / "research/evidence/equal-origin.json"
    demand(digest(source) == PARENT and digest(ROOT / "research/DUAL_FLOOR_PROTOCOL.md") == PLAN, "study")
    prior = json.loads(source.read_bytes())
    demand(digest(har) == prior["har"], "HAR")
    groups = population(har)
    models, _, _ = fixture()
    cells = {}
    with TemporaryDirectory() as folder:
        lib = library(Path(folder))
        for start in (*OLD, *FRESH):
            draws = [draw(groups, start + i) for i in range(20)]
            for side, tag in enumerate(GROUPS):
                for w in WORLDS:
                    key = f"{start}/{tag}/{w}"
                    row = panel(lib, models, draws, side, w, prior["cells"][key])
                    cells[key] = row
                    out = row["methods"]["S"]
                    print(key, out["ref"]["net"], out["entry"]["later"], out["passed"], flush=True)
    return dict(schema="tfcd.dual-floor.v1", protocol=PLAN, parent=PARENT, har=digest(har), cells=cells)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    opt = p.parse_args()
    save(opt.output, score(opt.har))
