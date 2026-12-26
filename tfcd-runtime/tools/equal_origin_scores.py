"""Test whether a disjoint donor adds value when the receiver has the same sample budget."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
import numpy as np
from check_context_lock import votes
from cohort_alarm_scores import GROUPS, WORLDS, draw, population, switch
from fault_eval import demand, save
from issue_replay import issue
from issued_history_scores import TEST as OLD
from issued_history_scores import Visible, library, run
from live_context_eval import ROOT

from tfcd.artifacts import digest, fixture

PLAN = "7a0fa74928695d124fdbd1c61ecedfe480f99591d9b6674a6c0ee9c20d2095c6"
PARENT = "c7418fced6aad9cd5787562eceff4715b739e96d4fa66e90d538af5b370b56b3"
FRESH = (2027011601, 2027011701, 2027011801)
ARMS = "LDRPGWM"
COMPARE = ("PL", "PD", "PR", "PG", "PW", "PM", "DL")


def negatives(seed, side, labels, ids):
    demand(len(labels) == len(ids) == 24, "donor prefix")
    loose = np.asarray(labels)[np.random.default_rng([seed, side, 111]).permutation(24)]
    tight = np.array(labels, copy=True)
    mean = tight.astype(float)
    fixed = 0
    orbit = 1
    rng = np.random.default_rng([seed, side, 112])
    for person in sorted(set(ids)):
        ix = np.flatnonzero(np.asarray(ids) == person)
        n = len(ix)
        positives = int(tight[ix].sum())
        orbit *= math.comb(n, positives)
        fixed += n if positives in (0, n) else 0
        mean[ix] = positives / n
        tight[ix] = tight[rng.permutation(ix)]
    return (loose, tight, mean), [fixed, orbit, int(sum(loose != labels)), int(sum(tight != labels))]


def fitting(key, x, y, other, targets):
    if key == "L":
        return hard.ridge_fit(x[:24], y[:24])
    if key == "R":
        return hard.ridge_fit(x, y)
    if key == "D":
        other = x[:24]
        targets = y[:24]
    return hard.ridge_fit(np.vstack([other, x[:24]]), np.r_[targets, y[:24]])


class Delayed:
    """Fit after 48 receipts. Clock 48 maps to step 24 of the original selector."""

    def __init__(self, mode, x, people, other, labels):
        self.mode, self.x, self.people, self.other, self.labels = mode, x, people, other, labels
        self.issued = []
        self.truth = []
        self.advice = []
        self.visible = Visible()
        self.beta = None

    def receive(self, t, ok):
        if t < 48:
            demand(len(self.truth) == t and len(self.issued) == t + 1, "receipt order")
            self.truth.append(self.issued[t] ^ int(not ok))
        else:
            self.visible.record(ok)

    def choose(self, t, d, h):
        if t < 48:
            self.issued.append(h if t < 2 else d)
            return d
        if t == 48:
            demand(len(self.truth) == 48, "unsettled fit")
            self.beta = fitting(self.mode, self.x[:48], self.truth, self.other, self.labels)
        a = int(self.x[t] @ self.beta[:4] + self.beta[4] >= 0.5)
        self.advice.append(a)
        return self.visible.select(t - 24, self.people[t], a, h, d)


def costs(result, ref, y, ids, member, flipped, cuts):
    ledger = Counter()
    draws = Counter()
    first = loss = minimum = 0
    for t in range(84, 680):
        s = int(result[t] == y[t]) - int(ref[t] == y[t])
        if s and ids[t] not in draws:
            first += int(s > 0)
            loss += int(s < 0)
            draws[ids[t]] = 1
        ledger[ids[t]] += s
        minimum = min(minimum, ledger[ids[t]])
    steps = [int(result[t] == y[t]) - int(ref[t] == y[t]) for t in range(84, 680)]
    ok = sum(v for t, v in enumerate(steps, 84) if member[t])
    return dict(
        net=sum(steps),
        change=ok,
        stable=sum(steps) - ok,
        after=sum(v for t, v in enumerate(steps, 84) if member[t] and t >= cuts[0]),
        during=sum(v for t, v in enumerate(steps, 84) if flipped[t]),
        floor=-minimum,
        win=sum(s > 0 for s in ledger.values()),
        tie=sum(s == 0 for s in ledger.values()),
        loss=sum(s < 0 for s in ledger.values()),
        first_win=first,
        first_loss=loss,
        moves=sum(abs(s) for s in steps),
    )


def add(dst, part):
    worst = max(dst["floor"], part["floor"])
    dst.update(part)
    dst["floor"] = worst


def no_harm(r):
    return min(r[k] for k in ("change", "stable", "after", "during")) >= 0


def decide(arms, versus, h, k):
    for r in arms.values():
        r["passed"] = bool(r["moves"] and r["floor"] <= 1 and h + r["net"] >= max(h, k) and no_harm(r))
    for key, r in versus.items():
        r["better"] = bool(r["net"] > 0 and no_harm(r) and arms[key[0]]["passed"])
    return versus["PR"]["better"], all(versus[key]["better"] for key in versus if key.startswith("P"))


def certify(mark, advice, bells):
    mark.update(bytes(advice))
    mark.update(np.asarray(bells, dtype="<i2").tobytes())
    mark.update(b"\xff\xff")


def panel(lib, models, samples, side, w, start):
    trace = hashlib.sha256()
    home = near = original = 0
    stats = {k: Counter() for k in ARMS}
    versus = {k: Counter() for k in COMPARE}
    shuffle = []
    for i, (model, (streams, cuts)) in enumerate(zip(models, samples, strict=True)):
        x, base, people, order = streams[side]
        sx, sy, sp = streams[1 - side][:3]
        (g, u, m), counts = negatives(start + i, side, sy[:24], sp[:24])
        shuffle.append(counts)
        labels = dict(P=sy[:24], G=g, W=u, M=m)
        y, member, reg = switch(people, order, cuts, base, w)
        flipped = [a and b for a, b in zip(member, reg, strict=True)]
        (knn, _), (local, _) = votes(x, np.array(y), x[:0], lengths=(48,))
        h = list(map(int, local))
        native = run(lib, model, x, y, people, None, "native", trace)
        demand(h == [r[3] for r in native[1]], "baseline")
        home += sum(h[t] == y[t] for t in range(84, 680))
        near += sum(int(knn[t]) == y[t] for t in range(84, 680))
        original += sum(native[0][t] == y[t] for t in range(84, 680))
        issued = {}
        enabled = {}
        for key in ARMS:
            policy = Delayed(key, x, people, sx[:24] if key in labels else None, labels.get(key))
            act, _, actual = issue(lib, model, x, y, policy, trace)
            demand(act[:84] == native[0][:84] and actual == h, "changed baseline")
            demand(policy.truth == y[:48] and policy.visible.pending is None, "settlement")
            bells = [b + 24 for b in policy.visible.bells if b + 24 < 680]
            certify(trace, policy.advice, bells)
            enabled[key] = policy.visible.ready
            issued[key] = act
            r = costs(act, h, y, people, member, flipped, cuts)
            demand(r["floor"] <= 1, "prefix")
            add(stats[key], r)
            stats[key].update(
                dict(
                    armed=int(enabled[key]),
                    alarms=len(bells),
                    raw=int(np.count_nonzero(policy.advice[36:] == base[84:])),
                )
            )
        for key in COMPARE:
            a, b = key
            r = costs(issued[a], issued[b], y, people, member, flipped, cuts)
            pair = versus[key]
            add(pair, r)
            band = str(int(enabled[a])) + str(int(enabled[b]))
            pair["n" + band] += 1
            pair["delta" + band] += r["net"]
            demand(r["net"] == 0 or band != "00", "no qualification")
    primary, strong = decide(stats, versus, home, near)
    return dict(
        home=home,
        knn=near,
        native=original,
        trace=trace.hexdigest(),
        methods=stats,
        versus=versus,
        shuffle=shuffle,
        primary=primary,
        strong=strong,
    )


def score(har):
    parent = ROOT / "research/evidence/issued-history.json"
    demand(
        digest(parent) == PARENT and digest(ROOT / "research/EQUAL_ORIGIN_PROTOCOL.md") == PLAN,
        "provenance",
    )
    demand(digest(har) == json.loads(parent.read_bytes())["har"], "input")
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
                    out = panel(lib, models, draws, side, w, start)
                    cells[key] = out
                    print(key, out["primary"], out["strong"], out["versus"]["PR"]["net"], flush=True)
    return dict(
        schema="tfcd.equal-origin.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        test=list(FRESH),
        shuffle_fields=["frozen", "orbit", "global_flips", "within_flips"],
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.har))
