"""Study only proposals actually available in each intervention's own history."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
import numpy as np
from check_context_lock import votes
from check_expiry import Host
from fault_eval import demand, save
from issued_history_scores import Visible, library, run
from live_context_eval import ROOT, train_data
from local_sign_scores import HARD, PACK

from tfcd.artifacts import digest, fixture

PLAN = "80f49a178fca953be0c90bfc04ffd60c70e61607724eea4e84730d3d6c0e4117"
SEEDS = (20200, 2027011201, 2027011301)
MODES = ("direct", "direct_id", "turn", "turn_id", "fixed", "fixed_id")
FIELDS = (
    "correct",
    "warm",
    "qualified",
    "bells",
    "changed",
    "wins",
    "losses",
    "up",
    "even",
    "down",
    "depth",
    "vs_knn",
    "live_add",
    "live_hurt",
    "different",
    "first",
)


def panel_input(bank, raw, track, i, start, reverse):
    (x, y, _, _, _, _, _), owners = bank
    if track == "real":
        rng = np.random.default_rng([start + i, 55])
        stream, truth, index = hard.draw_balanced(x, y, rng)
        p = owners[index].tolist()
        truth = truth ^ np.array([hard.rule_at(t, reverse) for t in range(680)])
    else:
        stream, truth = hard.founder_pack("margin", i, raw, start + i, {}, reverse, None)[:2]
        p = [0] * 680
    return stream, truth, p


def simulate(lib, m, x, y, ids, mode, mark):
    demand(mode in MODES, "mode")
    v = Host(lib, m, x, y)
    ch, actor, w = v.addr
    f = v.frame
    policy = Visible()
    closed = []
    local = []
    live = []
    prior = None
    witnessed = []
    frozen = None
    for t in range(681):
        reward = 2 if not t else int(y[t - 1] == prior)
        if 0 < t <= 24:
            witnessed.append(prior ^ int(not reward))
        if policy.pending is not None:
            policy.record(reward)
        if t == 24 and mode.startswith("fixed"):
            frozen = hard.ridge_fit(x[:24], witnessed)
        now = 1 + 3999995 * t
        demand(
            lib.tfcd_begin(
                ch,
                actor,
                v.model.ctypes.data,
                v.x.ctypes.data + (t % 680) * 32,
                t,
                1 << 63,
                now,
                now,
                reward,
                8000000,
                1,
                f,
            )
            == 0,
            "begin",
        )
        d, h = f[9], f[10]
        act = d
        if 24 <= t < 680:
            a = d if frozen is None else int(np.r_[x[t], 1.0] @ frozen >= 0.5)
            who = ids[t] if mode.endswith("_id") else 0
            act = policy.select(t, who, a, h, d)
            if mode.startswith("direct") and act != d:
                act = h
                policy.pending = (*policy.pending[:-1], act)
        if 60 <= t < 680:
            rc = lib.tfcd_history_before(actor, now + 10, f, act)
        else:
            rc = lib.tfcd_seal(actor, now + 10, 8000000, 1, f)
        demand(rc == 0 and f[9] == d and f[12] == int(t < 2) and f[11] == (h if t < 2 else act), "actual")
        prior = f[11]
        status = lib.tfcd_microstep(ch, w, v.model.ctypes.data, 1, 1 << 63, 0, v.record)
        demand(status == int(t > 0), "receipt")
        if t:
            demand(v.record[0] == t - 1 and lib.tfcd_submit(ch, w, 1) == 0, "next model")
        mark.update(bytes(f))
        if t:
            mark.update(bytes(v.record))
        if t < 680:
            local.append(h)
            live.append(d)
            closed.append(prior)
    mark.update(hashlib.sha256(v.state()).digest())
    demand(policy.pending is None, "outstanding")
    return closed, local, live, policy


def row(test, original, y, ids, knn):
    issued, home, live, rule = test
    net = Counter()
    low = pos = neg = other = bad = delta = 0
    first = -1
    total = 0
    for t in range(60, 680):
        gain = int(issued[t] == y[t]) - int(home[t] == y[t])
        net[ids[t]] += gain
        low = min(low, net[ids[t]])
        pos += gain > 0
        neg += gain < 0
        if live[t] != home[t]:
            other += int(live[t] == y[t])
            bad += int(live[t] != y[t])
        if live[t] != original[t]:
            if first < 0:
                first = t
            delta += 1
        total += int(issued[t] == y[t])
    users = list(net.values())
    values = [
        total,
        rule.warm,
        int(rule.ready),
        len(rule.bells),
        pos + neg,
        pos,
        neg,
        sum(a > 0 for a in users),
        users.count(0),
        sum(a < 0 for a in users),
        -low,
        total - knn,
        other,
        bad,
        delta,
        first,
    ]
    changed = np.array(issued[60:]) != home[60:]
    return dict(
        values=values, alarms=rule.bells, changes=np.packbits(changed, bitorder="little").tobytes().hex()
    )


def measure(items, h, k):
    total = dict(zip(FIELDS, zip(*(r["values"] for r in items), strict=True), strict=True))
    scores = sum(total["correct"])
    depth = max(total["depth"])
    admit = sum(total["changed"])
    demand(scores == h + sum(total["wins"]) - sum(total["losses"]), "count")
    return dict(
        rows=items,
        correct=scores,
        depth=depth,
        changed=admit,
        passed=depth <= 1 and admit > 0 and scores >= max(h, k),
    )


def panel(lib, models, examples, old):
    mark = hashlib.sha256()
    blocks = {a: [] for a in MODES}
    history = []
    for i, (x, y, p) in enumerate(examples):
        (knn, _), (fallback, _) = votes(x, y, x[:0], lengths=(48,))
        home = list(map(int, fallback))
        k = sum(int(int(u) == t) for u, t in zip(knn[60:], y[60:], strict=True))
        n = run(lib, models[i], x, y, p, None, "native", mark)
        h = run(lib, models[i], x, y, p, None, "home", mark)
        demand(home[60:] == h[0][60:] and home == [b[3] for b in n[1]], "local")
        totals = [sum(int(a == t) for a, t in zip(tr[0][60:], y[60:], strict=True)) for tr in (n, h)] + [
            k
        ]
        if old:
            demand([old[kind][i]["correct_60"] for kind in ("native_on", "knn")] == [totals[0], k], "old")
        history.append(totals)
        for mode in MODES:
            test = simulate(lib, models[i], x, y, p, mode, mark)
            demand(test[0][:60] == n[0][:60] and test[1] == home, "warmup or changed H")
            stats = row(test, n[0], y, p, k)
            if mode.endswith("_id"):
                demand(stats["values"][10] <= 1, "individual safety")
                if len(set(p)) == 1:
                    demand(stats == blocks[mode[:-3]][-1], "one owner")
            blocks[mode].append(stats)
    n, h, k = map(sum, zip(*history, strict=True))
    return dict(
        original=history,
        native=n,
        home=h,
        knn=k,
        trace=mark.hexdigest(),
        modes={key: measure(v, h, k) for key, v in blocks.items()},
    )


def score(har):
    prior = ROOT / "research/evidence/hard.json"
    demand(
        digest(prior) == HARD
        and digest(Path(hard.__file__)) == PACK
        and digest(ROOT / "research/LIVE_PROPOSAL_PROTOCOL.md") == PLAN,
        "provenance",
    )
    ref = json.loads(prior.read_bytes())
    demand(digest(har) == ref["har_sha256"], "data")
    bank = train_data(har)
    models, raw, _ = fixture()
    cells = {}
    with TemporaryDirectory() as d:
        lib = library(Path(d))
        for start in SEEDS:
            for track in ("real", "margin"):
                for world, reverse in hard.WORLDS:
                    key = f"{start}/{track}/{world}"
                    old = ref["tracks"][track][world]["rows"] if start == SEEDS[0] else None
                    samples = [panel_input(bank, raw, track, i, start, reverse) for i in range(20)]
                    item = panel(lib, models, samples, old)
                    cells[key] = item
                    print(
                        key,
                        item["home"],
                        item["knn"],
                        [(r["correct"], r["depth"], r["passed"]) for r in item["modes"].values()],
                        flush=True,
                    )
    return dict(
        schema="tfcd.live-proposal.v1",
        protocol=PLAN,
        hard=HARD,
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
