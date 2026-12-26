"""Measure selection on disagreement and compare the same strategy on a different history."""

import argparse
import hashlib
import json
from collections import Counter, deque
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
import numpy as np
from anchor_return_scores import monitor
from check_context_lock import votes
from check_expiry import Host
from fault_eval import demand, save
from issue_replay import issue
from issued_history_scores import library, run
from live_context_eval import ROOT, train_data
from live_proposal_scores import SEEDS, panel_input

from tfcd.artifacts import digest, fixture

PLAN = "57a8762fa6cb7f7f11a229eec41fdbb92da92e7f6ce4c14320619db6788b979a"
PARENT = "02d4fad1f1cc791241b89fc786f99c3099355b2b8882cfc776ce2b744e328708"
STARTS = (*SEEDS, 2027011401, 2027011501)
FIELDS = [
    "score",
    "uses",
    "win",
    "loss",
    "first_lost",
    "up",
    "tie",
    "down",
    "worst",
    "against_k",
    "total_right",
    "split_right",
    "split_wrong",
]
SHADOW = ["score", "uses", "altered", "moved"]
NAMES = ("live", "frozen", "linear")


class AdvicePolicy:
    def __init__(self, owners, source, split):
        self.owners = owners
        self.source = source
        self.split = split
        self.recent = deque(maxlen=24)
        self.balance = Counter()
        self.warm = self.ones = 0
        self.can = False
        self.previous = None
        self.advice = []

    def receive(self, t, ok):
        if t < 24:
            return
        j, a, h, z = self.previous
        demand(t == j and ok in (0, 1), "receipt")
        self.previous = None
        good = (a == z) == bool(ok)
        if t < 60:
            self.warm += good
            self.ones += a
            self.can = self.warm >= 24 and 3 <= self.ones <= 33
        elif z != h:
            self.balance[self.owners[t]] += 1 if ok else -1
            demand(self.balance[self.owners[t]] >= -1, "credit")
        self.recent.append(0 if self.split and a == h else (1 if good else -1))

    def choose(self, t, d, h):
        if t < 24:
            return d
        demand(self.previous is None, "unsettled")
        a = d if self.source is None else int(self.source[t - 24])
        self.advice.append(a)
        take = self.can and sum(self.recent) >= 2 and self.balance[self.owners[t]] >= 0
        z = d if t < 60 else (a if take else h)
        self.previous = t, a, h, z
        return z


def early(lib, m, x, y):
    v = Host(lib, m, x, y)
    prev = None
    labels = []
    for t in range(25):
        if t:
            labels.append(prev ^ int(prev != int(y[t - 1])))
        v.next(t, prev, "timely")
        prev = v.frame[11]
    checkpoint = v.state()
    frozen = [
        lib.tfcd_recall(v.addr[1], v.model.ctypes.data, v.x.ctypes.data + 32 * t, v.frame[5])
        for t in range(24, 680)
    ]
    demand(frozen[0] == prev and set(frozen) <= {0, 1} and v.state() == checkpoint, "frozen query")
    fixed = np.column_stack((x[24:], np.ones(656))) @ hard.ridge_fit(x[:24], labels)
    return frozen, (fixed >= 0.5).astype(int).tolist()


def alarms(a, y, cuts):
    armed, right, bells, _ = monitor(a, y[24:], 8)
    counts = [sum(0 < q - c <= 42 for q in bells) for c in cuts]
    return [
        int(armed),
        int(right),
        sum(n > 0 for n in counts),
        sum(max(0, n - 1) for n in counts),
        len(bells) - sum(counts),
        bells,
    ]


def detail(actions, advice, h, y, ids, k):
    uses = []
    seen = set()
    lost = add = sub = worst = right = plus = minus = 0
    book = Counter()
    for t in range(60, 680):
        a, z = advice[t - 24], actions[t]
        user = ids[t]
        good = int(a == int(y[t]))
        right += good
        plus += int(good and a != h[t])
        minus += int(not good and a != h[t])
        uses.append(z != h[t])
        book[user] += 0
        if z != h[t]:
            demand(a == z, "unoffered")
            lost += int(user not in seen and not good)
            seen.add(user)
            add += good
            sub += 1 - good
            book[user] += 2 * good - 1
            worst = min(worst, book[user])
    total = sum(int(actions[t] == int(y[t])) for t in range(60, 680))
    demand(worst >= -1, "individual")
    return dict(
        values=[
            total,
            sum(uses),
            add,
            sub,
            lost,
            sum(q > 0 for q in book.values()),
            sum(q == 0 for q in book.values()),
            sum(q < 0 for q in book.values()),
            -worst,
            total - k,
            right,
            plus,
            minus,
        ],
        changes=np.packbits(uses, bitorder="little").tobytes().hex(),
    )


def off_policy(advice, h, y, p, split, actual, own):
    policy = AdvicePolicy(p, advice, split)
    actions = []
    for t in range(680):
        z = policy.choose(t, h[t], h[t])
        policy.receive(t, int(z == y[t]))
        actions.append(z)
    return [
        sum(int(a == b) for a, b in zip(actions[60:], y[60:], strict=True)),
        sum(a != b for a, b in zip(actions[60:], h[60:], strict=True)),
        sum(a != b for a, b in zip(actions[60:], actual[60:], strict=True)),
        sum(a != b for a, b in zip(advice[36:], own[36:], strict=True)),
    ]


def panel(lib, m, x, y, p, cuts, mark):
    original = run(lib, m, x, y, p, None, "native", mark)
    local = run(lib, m, x, y, p, None, "home", mark)
    (near, _), (fallback, _) = votes(x, y, x[:0], lengths=(48,))
    h = list(map(int, fallback))
    demand([v[3] for v in original[1]] == h == [v[3] for v in local[1]], "base")
    k = sum(int(a == str(int(b))) for a, b in zip(near[60:], y[60:], strict=True))
    n, q = [sum(int(state[0][t] == y[t]) for t in range(60, 680)) for state in (original, local)]
    f, linear = early(lib, m, x, y)
    paths = dict(native=original[0][24:], home=[v[0] for v in local[1][24:]], frozen=f, linear=linear)
    result = {}
    for name in NAMES:
        source = paths.get(name)
        for split in (True, False):
            policy = AdvicePolicy(p, source, split)
            z, d, actual = issue(lib, m, x, y, policy, mark)
            demand(policy.previous is None and actual == h and z[:60] == original[0][:60], "prefix")
            advice = policy.advice
            demand(advice == (d[24:] if name == "live" else source), "own proposal")
            row = detail(z, advice, h, y, p, k)
            for other in ("native", "home"):
                proxy = paths[other] if source is None else source
                row[other] = off_policy(proxy, h, y, p, split, z, advice)
                if source is not None:
                    demand(row[other] == [*row["values"][:2], 0, 0], "fixed control")
            result[name + ("_split" if split else "_all")] = row
    return dict(
        original=[n, q, k], signals={key: alarms(a, y, cuts) for key, a in paths.items()}, arms=result
    )


def score(har):
    prior = ROOT / "research/evidence/live-proposal.json"
    demand(
        digest(prior) == PARENT and digest(ROOT / "research/PROPOSAL_EFFECT_PROTOCOL.md") == PLAN,
        "protocol",
    )
    saved = json.loads(prior.read_bytes())
    demand(digest(har) == saved["har"], "input")
    bank = train_data(har)
    models, raw, _ = fixture()
    cells = {}
    with TemporaryDirectory() as d:
        lib = library(Path(d))
        for start in STARTS:
            for world, rev in hard.WORLDS:
                name = f"{start}/real/{world}"
                mark = hashlib.sha256()
                rows = [
                    panel(
                        lib,
                        models[i],
                        *panel_input(bank, raw, "real", i, start, rev),
                        [160, 300, 420, 560] if rev else [],
                        mark,
                    )
                    for i in range(20)
                ]
                if start in SEEDS:
                    demand([r["original"] for r in rows] == saved["cells"][name]["original"], "paired")
                goals = list(map(sum, zip(*(r["original"] for r in rows), strict=True)))
                methods = {}
                for key in rows[0]["arms"]:
                    scores = [r["arms"][key]["values"] for r in rows]
                    sums = list(map(sum, zip(*scores, strict=True)))
                    sums[8] = max(v[8] for v in scores)
                    ok = sums[0] >= max(goals[1:]) and sums[1] > 0 and sums[8] <= 1
                    methods[key] = dict(total=sums, passed=ok)
                cells[name] = dict(base=goals, rows=rows, trace=mark.hexdigest(), methods=methods)
                print(name, goals, [v["total"][0] for v in methods.values()], flush=True)
    return dict(
        schema="tfcd.proposal-effect.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        fields=FIELDS,
        proxy=SHADOW,
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.har))
