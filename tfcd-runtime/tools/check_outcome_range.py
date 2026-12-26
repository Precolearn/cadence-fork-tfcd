"""Rebuild the archive and use an explicit set of possible sums for each history histogram."""

import argparse
import hashlib
import json
from functools import lru_cache
from itertools import product, repeat
from pathlib import Path

import numpy as np
from check_local_witness import datasets
from check_validity import ROOT, require, sha

PLAN = "11fbead3bfa9d6c99519b36397253a59b05d27eb2500e8f446b8213de5ed610e"
PREVIOUS = "1b42dce17221428af5979049ed536d3223785a4058cf03205acf9c2a911484a2"
COLUMNS = [
    "steps",
    "H",
    "C",
    "elected",
    "lead",
    "unknown",
    "trail",
    "borrowed",
    "wins",
    "losses",
    "joint_loss",
    "uncertain",
    "after_success",
    "expired",
    "first_loss",
    "harm_end",
    "harm_prefix",
    "floor",
    "person_paths",
    "person_prefix",
    "person_floor",
    "people_hurt",
    "first20",
    "return20",
    "switched_back",
    "timely",
]
PAIRS = [
    "same",
    "alternate",
    "score",
    "direct",
    "indirect",
    "different",
    "harm_end",
    "harm_prefix",
    "floor",
    "person_paths",
    "person_prefix",
    "person_floor",
    "people_hurt",
]
WORLDS = ["fixed", "fault", "change", "r8", "r20", "r36", "burst", "masked"]
SPAN = [0, 0, 120, 8, 20, 36, 0, 120]
RULES = {"free": {0, 1, 2}, "atmost": {0, 1}, "atleast": {1, 2}, "unique": {1}}
MAIN = "atleast-1-8-4"


def support(history, rule, bad):
    sums = {(0, 0)}
    for owner, result in history:
        steps = {
            (b - a, int((a, b)[owner] != result))
            for a, b in product(range(2), repeat=2)
            if a + b in RULES[rule]
        }
        sums = {(total + add, n + e) for total, n in sums for add, e in steps if n + e <= bad}
    return {x for x, _ in sums}


@lru_cache
def catalog(rule, bad):
    table = np.full((9**4, 2), 99, "i1")
    for counts in product(range(9), repeat=4):
        if sum(counts) > 8:
            continue
        rows = [entry for j, count in enumerate(counts) for entry in repeat(divmod(j, 2), count)]
        possible = support(rows, rule, bad)
        table[sum(z * 9**i for i, z in enumerate(counts))] = min(possible), max(possible)
    return table


def original_clock(points, t):
    # Physical slots in slot order, with a stable sort at equal similarities.
    units = points * (1 / np.sqrt(sum(z * z for z in points.transpose(2, 0, 1))))[:, :, None]
    final = np.arange(120)[:, None] - t
    owner = final - ((final - np.arange(24)) % 24)
    pos = owner.clip(min=0)
    dot = sum(units[:, :, None, i] * units[:, pos, i] for i in range(4))
    dot[:, owner < 0] = -np.inf
    best = np.argsort(-dot, kind="stable")[:, :, :3]
    index = np.take_along_axis(pos[None], best, axis=2)
    value = (np.take_along_axis(dot, best, axis=2) - 0.7).clip(min=0) / 0.3
    return index, value


def prediction(neighbors, credit):
    index, value = neighbors
    # The score difference of the signed memory equals a vote for the implied bit.
    m = credit.shape[0]
    coef = (credit.astype(float) * 2 - 1)[np.arange(m)[:, None, None], index]
    return (coef * value).sum(2) > 0


def trace(local, shared, shown, rule, e, w, d):
    n = len(local)
    table = catalog(rule, e)
    # One base-9 digit per possible received (route,bit). Equal actions do not vote.
    powers = np.array([1, 9, 81, 729])
    code = np.zeros(n, int)
    issued = local.copy()
    lower = np.zeros_like(local, "i1")
    upper = np.zeros_like(lower)
    digits = np.zeros(local.shape, int)
    replies = np.zeros_like(local)
    for t in range(d, 120):
        j = t - d
        observed = issued[:, j] == shown[:, j]
        replies[:, j] = observed
        use = (issued[:, j] != local[:, j]) * 2 + observed
        digits[:, j] = np.where(local[:, j] == shared[:, j], 0, powers[use])
        code += digits[:, j]
        if j >= w:
            code -= digits[:, j - w]
        if j >= w - 1:
            lower[:, t], upper[:, t] = table[code].T
            if t >= 24:
                switch = lower[:, t] > 0
                issued[switch, t] = shared[switch, t]
    require((upper <= w).all() and (lower >= -w).all(), "lookup")
    return local, issued, replies, lower, upper


def baseline(frozen, same, lie, alt, info):
    idx, weight = info
    row = np.arange(len(frozen))[:, None]
    inferred = np.zeros_like(frozen, "i1")
    out = np.zeros_like(frozen)
    pay = np.zeros_like(frozen)
    for t in range(120):
        bit = (inferred[row, idx[:, t]] * weight[:, t]).sum(1) > 0
        out[:, t] = bit
        pay[:, t] = np.where(bit == frozen[:, t], same[:, t], alt)
        inferred[:, t] = np.where(bit == (pay[:, t] ^ lie[:, t]), 1, -1)
    return out, pay


def harm(deltas, person):
    total = deltas.cumsum(1)
    running = np.minimum.accumulate(total, axis=1)[:, -1]
    accounts = []
    worst = []
    for i in np.unique(person):
        trace = np.where(person == i, deltas, 0).cumsum(1)
        accounts.append(trace[:, -1])
        worst.append(trace.min(1))
    balances = np.array(accounts)
    least = np.array(worst)
    return [
        sum(total[:, -1] < 0),
        sum(running < 0),
        min(0, min(running)),
        np.count_nonzero(balances < 0),
        np.count_nonzero(least < 0),
        min(0, least.min()),
        sum(balances.sum(1) < 0),
    ]


def collect(run, c, answer, person, switch, j, delay):
    local, sent, received, lo, hi = run
    g = lo > 0
    b = hi < 0
    m = local != sent
    paid = sent == answer
    cash = m * np.where(paid, 1, -1)
    start = switch[:, None]
    ages = np.arange(120) - start

    def after(offset):
        return cash[(ages >= offset) & (ages < offset + 20)].sum()

    ended = g[:, 24:-1] & ~(g[:, 25:] | b[:, 25:])
    last = (received & m)[:, 25 - delay : 120 - delay]
    active = g[:, 24:]
    lost = b[:, 24:]

    def changed(u, v):
        before = np.where(u, np.arange(96), 96).min(1)
        latest = np.where(v, np.arange(96), -1).max(1)
        return (before < latest).sum()

    timely = -1
    if j in range(2, 6):
        shift = ages - (0 if j == 2 else SPAN[j])
        prev, new = (g, b) if j == 2 else (b, g)
        timely = (prev[shift == 0] & ((shift >= 1) & (shift <= 8) & new).any(1)).sum()
    report = [
        active.size,
        (local[:, 24:] == answer[:, 24:]).sum(),
        (c[:, 24:] == answer[:, 24:]).sum(),
        paid[:, 24:].sum(),
        active.sum(),
        (~(active | lost)).sum(),
        lost.sum(),
        m.sum(),
        (cash > 0).sum(),
        (cash < 0).sum(),
        ((local == c) & ~paid)[:, 24:].sum(),
        ended.sum(),
        (ended & last).sum(),
        changed(active, lost),
        ((cash < 0) & (m.cumsum(1) == 1)).sum(),
        *harm(cash, person),
        after(0),
        after(SPAN[j]) if j in (3, 4, 5) else 0,
        changed(lost, active),
        timely,
    ]
    return list(map(int, report))


def counterfactual(run, answer, person, shown, alt, neighbors):
    h, a, _, _, _ = run
    paid = answer == a
    h0, score = baseline(a, paid, answer != shown, alt, neighbors)
    delta = paid.astype(int) - score
    direct = np.where(a != h, paid.astype(int) - int(alt), 0)
    outcome = [
        paid[:, 24:].sum(),
        score[:, 24:].sum(),
        delta.sum(),
        direct.sum(),
        (delta - direct).sum(),
        (h0 != h).sum(),
        *harm(delta, person),
    ]
    return list(map(int, outcome)), h0


def prepare(seed, x, y, p, shared):
    ids = sorted(set(p.tolist()))
    stamp = hashlib.sha256()
    data = []
    for group, i in product(range(seed.start + 48, seed.stop + 48), range(20)):
        rng = np.random.default_rng((20000 * group + 200 + i, 56))
        sample = np.hstack([rng.choice(np.flatnonzero(y == v), 340, replace=False) for v in (0, 1)])
        take = rng.permutation(sample)[:120]
        q = x[take].astype("<f8")
        owners = np.array([ids.index(v) for v in p[take]], "u1")
        k = 40 + int(np.random.default_rng((25123339, group, i)).integers(21))
        age = np.arange(120) - k

        def panel(lengths, take=take, age=age):
            return np.asarray([y[take] ^ ((age >= 0) & (age < v)) for v in lengths], "u1")

        truth = panel(SPAN)
        reported = panel((0, 1, 120, 8, 20, 36, 8, 0))
        stamp.update(
            bytes((group, i, k)) + q.tobytes() + owners.tobytes() + truth.tobytes() + reported.tobytes()
        )
        data.append((q, owners, truth, reported, k, shared[take]))
    return stamp.hexdigest(), tuple(map(np.stack, zip(*data, strict=True)))


def audit(points, person, y, r, k, c):
    groups = {}
    tiled = c.astype(bool).repeat(8, axis=0)
    labels = r.reshape(-1, 120).astype(bool)
    for delay in (1, 4):
        neighbors = original_clock(points, delay)
        h = prediction(tuple(x.repeat(8, axis=0) for x in neighbors), labels)
        for names, noise, length in product(RULES.keys(), (0, 1), (3, 8)):
            key = f"{names}-{noise}-{length}-{delay}"
            raw = trace(h, tiled, labels, names, noise, length, delay)
            counter = []
            twins = []
            history = hashlib.sha256()
            for j in range(8):
                run = tuple(x[j::8] for x in raw)
                history.update(np.ascontiguousarray(np.array(run, dtype="i1")).tobytes())
                counter.append(collect(run, c, y[:, j], person, k, j, delay))
                if key in (MAIN, "unique-1-8-4"):
                    items = []
                    for other in (1, 0):
                        result, hypo = counterfactual(run, y[:, j], person, r[:, j], other, neighbors)
                        items.append(result)
                        history.update(hypo.astype("u1").tobytes())
                    twins.append(items)
            groups[key] = dict(cases=counter, twins=twins, history=history.hexdigest())
    return groups


def verify(har, wisdm, report):
    prior = ROOT / "research/evidence/shared-return.json"
    require(sha(ROOT / "research/OUTCOME_RANGE_PROTOCOL.md") == PLAN and sha(prior) == PREVIOUS, "prior")
    require(
        sha(har) == "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
        and sha(wisdm) == "6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469",
        "archives",
    )
    expected = json.loads(report.read_bytes())
    archives = json.loads(prior.read_bytes())["panels"]
    panels = {}
    scores = dict.fromkeys(("gain", "returns", "personal", "alternate", "timely", "stable"), 0)
    total = 0
    for name, *args in datasets(har, wisdm):
        digest, params = prepare(*args)
        n = len(params[0])
        total += n
        require(digest == archives[name]["inputs"], "draw")
        groups = audit(*params)
        for key, value in groups.items():
            require(value == expected["panels"][name]["groups"][key], f"trace {name} {key}")
        record = groups[MAIN]
        for j, (values, pair) in enumerate(zip(record["cases"], record["twins"], strict=True)):
            row = dict(zip(COLUMNS, values, strict=True))
            if j >= 6:
                continue
            scores["gain"] += int(row["wins"] > row["losses"])
            scores["personal"] += int(row["person_prefix"] == 0)
            scores["alternate"] += int(pair[0][PAIRS.index("person_prefix")] == 0)
            if j >= 3:
                scores["returns"] += int(row["return20"] >= 1)
            if j >= 2:
                scores["timely"] += int(row["timely"] >= n - n // 10)
            if j == 0:
                scores["stable"] += int(row["expired"] <= n // 20)
        panels[name] = dict(inputs=digest, count=n, groups=groups)
        print(name, n, "checked", flush=True)
    require(
        total == 960
        and expected
        == dict(
            schema="tfcd.outcome-range.v1",
            protocol=PLAN,
            previous=PREVIOUS,
            primary=MAIN,
            worlds=WORLDS,
            columns=COLUMNS,
            paired=PAIRS,
            panels=panels,
            checks=scores,
        ),
        "report",
    )
    print(
        "Verified 32 conditions, 29,491,200 decisions, attainable supports and paired H-only histories."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "wisdm", "report"):
        cli.add_argument(key, type=Path)
    verify(**vars(cli.parse_args()))
