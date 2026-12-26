"""Replay matched extra labels and ordered advice on the same receiving stream."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
import numpy as np
from balanced_origin_draw import BASE, SOURCES, draw
from cascade_order_scores import Cascade
from check_context_lock import votes
from cohort_alarm_scores import population
from equal_origin_scores import Delayed
from fault_eval import demand, save
from issue_replay import issue
from issued_history_scores import library
from live_context_eval import ROOT

from tfcd.artifacts import digest, fixture

PLAN = "e20e58f03d21f2c139eb5c9bfdbe1c0cee64d02a68ba761eb7fcb68884e264e5"
PARENT = "f89cdbd9b44a1643c6c65c9caed37009aa9667a70a827a8c2128c985bd4a137c"
MODES = ("P", "T", "PR", "RP", "C", "W", "M", "Z", "G")
BENCH = ("R", "U/RP", "D/RP", "E/PR", "E/P", "E/T", "E/W", "E/M", "E/Z", "E/G")
# Differences are against R except for the prefix bound against H.
FIELDS = (
    "gain",
    "after",
    "inverted",
    "floor_H",
    "floor_R",
    "below",
    "up",
    "tie",
    "down",
    "moved",
    "external",
    "ready",
)


class Merged(Delayed):
    def choose(self, t, d, h):
        if t != 48:
            return super().choose(t, d, h)
        demand(len(self.truth) == 48, "unsettled fit")
        features = np.vstack((self.x[:48], self.other))
        labels = np.r_[self.truth, self.labels]
        self.beta = hard.ridge_fit(features, labels)
        a = int(self.x[t] @ self.beta[:4] + self.beta[4] >= 0.5)
        self.advice.append(a)
        return self.visible.select(t - 24, self.people[t], a, h, d)


class Guarded:
    """Compare an RP path against R after each issue. Never use the current label to issue."""

    def __init__(self, path):
        self.path = path
        self.diff = Counter()
        self.last = None

    def choose(self, t, d, h):
        demand(self.last is None, "pending")
        a = self.path.choose(t, d, h)
        key = self.path.who[t]
        ref = self.path.ref[t]
        out = ref if t >= 84 and self.diff[key] < 0 else a
        self.last = (t, key, ref, self.path.pending, h if t < 2 else out)
        return out

    def receive(self, t, ok):
        demand(self.last is not None, "unsolicited receipt")
        tick, key, ref, a, actual = self.last
        demand(t == tick, "late")
        y = actual ^ int(not ok)
        self.path.receive(t, a == y)
        if t >= 84:
            self.diff[key] += int(actual == y) - int(ref == y)
            demand(self.diff[key] >= -1, "reference bound")
        self.last = None


def transform(y, p, kind, start):
    if kind == "G":
        return np.random.default_rng([start, 963]).permutation(y)
    if kind == "Z":
        return np.full(24, 0.5)
    if kind not in ("W", "M"):
        return y
    v = y.astype(float)
    for person in np.unique(p):
        ix = p == person
        b = y[ix]
        demand(len(set(b)) == 2, "missing contrast")
        v[ix] = np.roll(b, 1) if kind == "W" else np.mean(b)
    if kind == "W":
        demand((v != y).sum() == 18, "weak control")
    return v


def controller(mode, x, who, u, v, p, start):
    target = transform(v, p, mode, start)
    args = ("P", x, who, u, target)
    if mode == "P":
        return Delayed(*args)
    if mode == "T":
        return Merged(*args)
    pair = Cascade("PR" if mode == "PR" else "RP", x, who, u, target)
    return Guarded(pair) if mode == "C" else pair


def stats(act, r, h, y, person, cut, flip, alternative, ready):
    home = Counter()
    gap = Counter()
    floor_h = floor_r = after = inverse = changes = external = 0
    for t in range(84, 680):
        v = person[t]
        hit = int(act[t] == y[t])
        change = hit - int(r[t] == y[t])
        gap[v] += change
        home[v] += hit - int(h[t] == y[t])
        floor_h = max(floor_h, -home[v])
        floor_r = max(floor_r, -gap[v])
        changes += abs(change)
        after += change * int(t >= cut)
        inverse += change * int(flip[t])
        external += int(act[t] != r[t] and act[t] != h[t] and act[t] == alternative[t])
    counts = [sum(int((n > 0) - (n < 0) == s) for n in gap.values()) for s in (1, 0, -1)]
    return [
        sum(gap.values()),
        after,
        inverse,
        floor_h,
        floor_r,
        int(floor_r > 1),
        *counts,
        changes,
        external,
        int(ready),
    ]


def cap_cost(a, c, r, y, who):
    diff = Counter()
    after = Counter()
    for t in range(84, 680):
        person = who[t]
        open_now = diff[person] >= 0
        demand(c[t] == (a[t] if open_now else r[t]), "cap")
        step = int(a[t] == y[t]) - int(r[t] == y[t])
        if open_now:
            diff[person] += step
        else:
            after[person] += step
    return [
        sum(v < 0 for v in diff.values()),
        sum(after.values()),
        sum(max(v, 0) for v in after.values()),
        sum(min(v, 0) for v in after.values()),
    ]


def trial(lib, model, data, fold, k, world):
    start = BASE + 9 * fold + k
    return play(lib, model, data, draw(data, fold, k), start, world)


def play(lib, model, data, packet, start, world):
    ix, other, cuts = packet
    mark = hashlib.sha256()
    for j in (ix, *other.values(), cuts):
        mark.update(np.asarray(j, dtype="<u4").tobytes())
    x, y, people = [v[ix] for v in data[0]]
    flip = (np.searchsorted(cuts, np.arange(680), side="right") % 2 == 1) & (world == "all")
    y = (y ^ flip).tolist()
    who = people.tolist()
    (knn, _), (fallback, _) = votes(x, np.asarray(y), x[:0], lengths=(48,))
    h = list(map(int, fallback))
    receiver = Delayed("R", x, who, None, None)
    r, _, original = issue(lib, model, x, y, receiver, mark)
    demand(original == h and receiver.truth == y[:48], "receipt")

    def correct(seq):
        return sum(int(int(a) == b) for a, b in zip(seq[84:], y[84:], strict=True))

    common = [correct(a) for a in [h, knn, r]]
    own = stats(r, r, h, y, who, cuts[0], flip, r, receiver.visible.ready)
    demand(own[3] <= 1, "receiver")
    rows = {}
    cap = {}
    for source in SOURCES:
        u, v, p = [b[other[source]] for b in data[int(source == "E")]]
        direct = ordered = None
        for key in MODES:
            path = controller(key, x, who, u, v, p, start)
            act, _, original = issue(lib, model, x, y, path, mark)
            demand(original == h and act[:84] == r[:84], "common warmup")
            if key in ("P", "T"):
                alt = act
                ready = path.visible.ready
                if key == "P":
                    direct = act
            else:
                pair = path.path if key == "C" else path
                demand(pair.ref == r, "receiver changed")
                alt = pair.alt
                ready = pair.enabled
                if key in ("PR", "RP", "C"):
                    demand(alt == direct, "candidate changed")
                if key == "RP":
                    ordered = act
                if key == "C":
                    cap[source] = cap_cost(ordered, act, r, y, who)
            mark.update(bytes(alt[84:]))
            info = stats(act, r, h, y, who, cuts[0], flip, alt, ready)
            if key == "C":
                demand(info[3] <= 2 and info[4] <= 1, "cap floor")
                demand(rows[source + "/RP"][0] - info[0] == cap[source][1], "cap cost")
            else:
                demand(info[3] <= 1, "H floor")
            rows[source + "/" + key] = info
    return dict(scores=common, arms=rows, cap=cap, trace=mark.hexdigest())


def grade(rows):
    home, near, r = [sum(z["scores"][i] for z in rows) for i in range(3)]

    def result(key):
        return [
            (max if i in (3, 4) else sum)(z["arms"][key][i] for z in rows) for i in range(len(FIELDS))
        ]

    table = {k: result(k) for k in rows[0]["arms"]}
    table["R"] = [0] * len(FIELDS)
    target = table["E/RP"]
    gap = {key: [a - b for a, b in zip(target[:3], table[key][:3], strict=True)] for key in BENCH}
    credit = {s: table[s + "/RP"][0] - table[s + "/G"][0] for s in SOURCES}
    basic = bool(target[3] <= 1 and r + target[0] >= max(home, near) and target[10] > 0)
    wins = all(v[0] > 0 and min(v[1:]) >= 0 for v in gap.values())
    passed = basic and wins and credit["E"] > max(credit["D"], credit["U"])
    return dict(scores=[home, near, r], gap=gap, credit=credit, basic=basic, passed=passed, rows=rows)


def score(har):
    path = ROOT / "research/evidence/cascade-order.json"
    demand(digest(path) == PARENT and digest(har) == json.loads(path.read_bytes())["har"], "parent")
    demand(
        digest(ROOT / "research/BALANCED_ORIGIN_PROTOCOL.md") == PLAN
        and digest(ROOT / "tools/balanced_origin_draw.py")
        == "2dff0bd34a5529a537688b1a971ba147baaefcfb985a67455cf9c93db0622e94",
        "protocol",
    )
    models, _, _ = fixture()
    pools = population(har)
    cells = {}
    with TemporaryDirectory() as tmp:
        lib = library(Path(tmp))
        for fold in range(14):
            for w in ("fixed", "all"):
                key = f"{fold}/{w}"
                part = [trial(lib, models[(9 * fold + k) % 20], pools, fold, k, w) for k in range(9)]
                cells[key] = grade(part)
                print(key, cells[key]["gap"]["R"][0], cells[key]["passed"], flush=True)
    return dict(
        schema="tfcd.balanced-origin.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        fields=list(FIELDS),
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    opt = p.parse_args()
    save(opt.output, score(opt.har))
