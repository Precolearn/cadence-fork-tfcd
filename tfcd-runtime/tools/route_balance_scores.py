"""Use past disagreements only, recording gains before, during and after each switch."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
from anchor_return_scores import monitor
from check_context_lock import votes
from cohort_alarm_scores import GROUPS, SEEDS, WORLDS, draw, population, switch, variants
from fault_eval import demand, save
from live_context_eval import ROOT

from tfcd.artifacts import digest

PLAN = "05cb61efcd7dca2b2faa9364f93bc4b918e86582f214cd43735bf3169bc2d441"
PARENT = "50cc35f846a8d0e008cc3be7aa0f98463fdbacbf0cbe2dae90c9881f09f6eb67"
POLICIES = ("mixed", "streak", "continuous", "all", "individual", "alarm", "fixed", "oracle", "window")
FIELDS = (
    "loans",
    "net",
    "change",
    "stable",
    "later",
    "flipped",
    "direct",
    "inverse",
    "locked",
    "floor",
    "episode",
    "users",
    "both_wrong",
    "borrow_after",
    "benefit",
    "harm",
)


def push(state, wins, keep):
    n, w = state
    return (n * keep // 100 + 1000, w * keep // 100 + 1000 * wins)


def accepts(own, others, balance, method):
    if balance < 0:
        return False
    n, w = own
    m, v = others
    t = 13 if balance == 0 else 11
    if method == "individual":
        return 20 * (w + 2000) > t * (n + 4000)
    if method == "all":
        return 20 * (v + 2000) > t * (m + 4000)
    return 20 * (w * (m + 4000) + 4000 * (v + 2000)) > t * (n + 4000) * (m + 4000)


def policy(name, guess, home, who, truth, ready, ticks, pose, oracle=None):
    """Inputs start at 24. A receipt for t cannot be used for the same choice."""
    charge = Counter()
    streak = Counter()
    prior = defaultdict(lambda: (0, 0))
    private = defaultdict(lambda: (0, 0))
    own = defaultdict(deque)
    global_errors = deque(maxlen=24)
    use = []
    for i, (a, h, p) in enumerate(zip(guess, home, who, strict=True)):
        if i:
            j = i - 1
            b = who[j]
            route = int(guess[j] == home[j])
            # The issued decision and its single receipt determine the label.
            issued = home[j] ^ int(j >= 36 and use[j - 36])
            paid = issued == truth[j]
            answer = issued ^ int(not paid)
            win = int(home[j] != answer)
            if j >= 36 and use[j - 36]:
                charge[b] += 1 if paid else -1
            streak[b, route] = streak[b, route] + 1 if win else 0
            prior[route] = push(prior[route], win, 98)
            private[b, route] = push(private[b, route], win, 90)
            evidence = 1 if guess[j] != answer else -1
            own[b].append((j, evidence))
            global_errors.append(evidence)
        if i < 36:
            continue
        if i + 24 in ticks and name in ("mixed", "individual", "all"):
            private.clear()
            prior.clear()
        r = int(a == h)
        bal = charge[p]
        if name == "streak":
            take = streak[p, r] >= (1 if bal > 0 else 2)
        elif name == "alarm":
            take = r == pose[i - 36]
        elif name == "fixed":
            take = not r
        elif name == "oracle":
            take = r == oracle[i - 36]
        elif name == "window":
            d = own[p]
            while d and d[0][0] < i - 64:
                d.popleft()
            score = sum(v for _, v in d)
            if abs(score) < 2:
                trend = sum(global_errors)
                take = abs(trend) >= 8 and r == int(trend > 0)
            else:
                take = r == int(score > 0)
        else:
            demand(name in ("mixed", "continuous", "all", "individual"), "route rule")
            take = accepts(private[p, r], prior[r], bal, name)
        used = bool(take and ready and bal >= 0)
        use.append(used)
    return use


def grade(take, guess, home, who, y, change, mask, cuts):
    gain = [int(t) * (1 if h != b else -1) for t, h, b in zip(take, home, y, strict=True)]
    net = Counter()
    segment = Counter()
    worst = low = 0
    for tick, (person, v) in enumerate(zip(who, gain, strict=True), 60):
        if tick in cuts:
            segment.clear()
        net[person] += v
        segment[person] += v
        worst = min(worst, net[person])
        low = min(low, segment[person])
    demand(worst >= -1, "realized floor")
    affected = sum(v for a, v in zip(change, gain, strict=True) if a)
    post = sum(v for i, (a, v) in enumerate(zip(change, gain, strict=True), 60) if a and i >= cuts[0])
    during = sum(v for a, v in zip(mask, gain, strict=True) if a)
    direct = sum(v for a, h, v in zip(guess, home, gain, strict=True) if a != h)
    missed = sum(a == h != b for a, h, b in zip(guess, home, y, strict=True))
    post_uses = sum(
        abs(v) for i, (a, v) in enumerate(zip(change, gain, strict=True), 60) if a and i >= cuts[0]
    )
    return [
        sum(take),
        sum(gain),
        affected,
        sum(gain) - affected,
        post,
        during,
        direct,
        sum(gain) - direct,
        sum(v < 0 for v in net.values()),
        -worst,
        -low,
        len(net),
        missed,
        post_uses,
        gain.count(1),
        gain.count(-1),
    ]


def row(raw, side, cuts, world, prior, mark):
    x, base, people, order = raw[side]
    y, affected, regime = switch(people, order, cuts, base, world)
    guess = variants(*raw[1 - side][:2], x)[0]
    (near, _), (h, _) = votes(x, np.array(y), x[:0], lengths=(48,))
    home = list(map(int, h))

    def hit(a):
        return sum(int(v) == b for v, b in zip(a[60:], y[60:], strict=True))

    enabled, _, ticks, pose = monitor(guess, y[24:], 8)
    demand(
        [cuts, ticks, [hit(h), hit(near)], int(enabled)]
        == [prior[0], prior[1], prior[2][1:], prior[3][0]],
        "cohort replay",
    )
    flip = [int(a and r) for a, r in zip(affected[60:], regime[60:], strict=True)]
    for data in (people, y, guess, home, list(map(int, near)), flip):
        mark.update(bytes(data))
    methods = []
    for name in POLICIES:
        take = policy(
            name,
            guess,
            home[24:],
            people[24:],
            y[24:],
            enabled,
            ticks,
            pose,
            flip if name == "oracle" else None,
        )
        mark.update(bytes(take))
        out = grade(take, guess[36:], home[60:], people[60:], y[60:], affected[60:], flip, cuts)
        if name == "alarm":
            demand([out[i] for i in (1, 0, 2, 3, 8, 9)] == prior[3][7:13], "reference check")
        methods.append(out)
    return methods


def summarize(rows, home, knn):
    out = {}
    for key, arm in zip(POLICIES, zip(*rows, strict=True), strict=True):
        sums = {
            k: (max if k in ("floor", "episode") else sum)(a)
            for k, a in zip(FIELDS, zip(*arm, strict=True), strict=True)
        }
        ok = sums["net"] >= max(0, knn - home)
        out[key] = dict(
            **sums,
            scores_ok=ok,
            passed=ok
            and sums["loans"] > 0
            and sums["floor"] <= 1
            and all(sums[t] >= 0 for t in ("change", "stable", "later", "flipped")),
        )
    return out


def score(har):
    source = ROOT / "research/evidence/cohort-alarm.json"
    demand(
        digest(ROOT / "research/ROUTE_BALANCE_PROTOCOL.md") == PLAN and digest(source) == PARENT,
        "provenance",
    )
    old = json.loads(source.read_bytes())
    demand(digest(har) == old["har"], "input")
    groups = population(har)
    cells = {}
    for s in SEEDS:
        inputs = [draw(groups, s + i) for i in range(20)]
        for index, side in enumerate(GROUPS):
            for world in WORLDS:
                key = f"{s}/{side}/{world}"
                before = old["cells"][key]
                mark = hashlib.sha256()
                data = [
                    row(raw, index, cuts, world, prior, mark)
                    for (raw, cuts), prior in zip(inputs, before["pairs"], strict=True)
                ]
                home, knn = before["home"], before["knn"]
                results = summarize(data, home, knn)
                cells[key] = dict(
                    trace=mark.hexdigest(),
                    home=home,
                    knn=knn,
                    methods=results,
                    primary=[v[0] for v in data],
                )
                g = results["mixed"]
                print(key, g["passed"], g["net"], g["change"], g["flipped"], flush=True)
    return dict(
        schema="tfcd.route-balance.v1",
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
    args = p.parse_args()
    save(args.output, score(args.har))
