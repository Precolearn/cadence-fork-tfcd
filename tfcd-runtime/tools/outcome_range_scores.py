"""What can delayed outcomes say about H and C, and what remains unknowable about H alone?"""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import hard_eval as hard
import numpy as np
from fault_eval import demand
from local_geometry_scores import units
from local_witness_scores import ROOT, cohorts
from shared_return_scores import KINDS, LENGTHS, SCOPE, branches

from tfcd.artifacts import digest

PLAN = "11fbead3bfa9d6c99519b36397253a59b05d27eb2500e8f446b8213de5ed610e"
PREVIOUS = "1b42dce17221428af5979049ed536d3223785a4058cf03205acf9c2a911484a2"
CONTRACTS = ("free", "atmost", "atleast", "unique")
COLS = [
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
PAIRED = [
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
PRIMARY = "atleast-1-8-4"
CONTROLS = (PRIMARY, "unique-1-8-4")


def bounds(rule, sent_c, success, different):
    """Contribution from one settled row. The other action may be tied."""
    sign = np.where(sent_c, 1, -1)
    delta = np.where(different, sign * np.where(success, 1, -1), 0)
    forced = (rule == "unique") | ((rule == "atmost") & success) | ((rule == "atleast") & ~success)
    return np.minimum(delta, np.where(forced, delta, 0)), np.maximum(delta, np.where(forced, delta, 0))


def extrema(lo, hi, down, up, errors):
    """Each of the two attainable endpoints may use a different error position."""
    left, right = lo.sum(-1), hi.sum(-1)
    if errors:
        left = left - np.maximum(0, down.max(-1))
        right = right + np.maximum(0, up.max(-1))
    return left, right


def directions(lo, hi):
    return (lo > 0).astype(np.int8) - (hi < 0)


def geometry(data, d):
    # Later feedback changes which 24 rows have arrived, not the slot of a given row.
    ticks = data.shape[1]
    x = units(data.reshape(-1, 4)).reshape(data.shape)
    pos = np.arange(ticks)[:, None] - d - np.arange(24)
    sim = np.where(pos[None] >= 0, (x[:, np.maximum(pos, 0)] * x[:, :, None]).sum(3), -np.inf)
    slot = np.broadcast_to(pos % 24, sim.shape)
    order = np.lexsort((slot, -sim), axis=-1)[:, :, :3]
    ix = np.maximum(np.take_along_axis(pos[None], order, axis=2), 0)
    value = np.maximum(np.take_along_axis(sim, order, axis=2) - 0.7, 0) / 0.3
    return ix, value


def memory(entry, feedback, near, weight):
    a = np.take_along_axis(entry, near, axis=1)
    r = np.take_along_axis(feedback, near, axis=1)
    signed = np.where(r, weight, -weight)
    left = np.where(a, 0.0, signed).sum(1)
    right = np.where(a, signed, 0.0).sum(1)
    return right > left


def play(lookup, c, receive, d, rule=None, errors=0, w=8):
    """Only receive(j, actual_action) supplies a result. A rule of None is never-borrow H."""
    ix, power = lookup
    sent = np.zeros_like(c, bool)
    seen = np.zeros_like(sent)
    local = np.zeros_like(sent)
    edges = np.zeros((4, *c.shape), np.int8)
    low = np.zeros(c.shape, np.int8)
    high = np.zeros_like(low)
    for t in range(c.shape[1]):
        j = t - d
        if j >= 0:
            seen[:, j] = receive(j, sent[:, j])
            if rule is not None:
                diff = local[:, j] != c[:, j]
                borrowed = sent[:, j] != local[:, j]
                lower, upper = bounds(rule, borrowed, seen[:, j], diff)
                a, b = bounds(rule, borrowed, ~seen[:, j], diff)
                edges[:, :, j] = lower, upper, lower - a, b - upper
                if j + 1 >= w:
                    low[:, t], high[:, t] = extrema(*edges[:, :, j + 1 - w : j + 1], errors)
        local[:, t] = memory(sent, seen, ix[:, t], power[:, t])
        sent[:, t] = np.where((t >= 24) & (low[:, t] > 0), c[:, t], local[:, t])
    return local, sent, seen, low, high


def risks(gain, owner, size):
    # A path is one 120-item replay. Each participant also has a separate account per path.
    n, width = gain.shape
    totals = gain.sum(1)
    cumulative = gain.cumsum(1)
    account = np.zeros((n, size), int)
    lowest = np.zeros_like(account)
    for t in range(width):
        k = np.arange(n), owner[:, t]
        account[k] += gain[:, t]
        lowest[k] = np.minimum(lowest[k], account[k])
    demand(np.array_equal(account.sum(1), totals), "owner identity")
    return [
        (totals < 0).sum(),
        (cumulative.min(1) < 0).sum(),
        min(0, cumulative.min()),
        (account < 0).sum(),
        (lowest < 0).sum(),
        lowest.min(),
        (account.sum(0) < 0).sum(),
    ]


def episodes(st, k, kind):
    n = len(k)
    where = k + LENGTHS.get(kind, 0)
    now = st[np.arange(n), where]
    after = st[np.arange(n)[:, None], where[:, None] + np.arange(1, 9)]
    want = 1 if kind in LENGTHS else -1
    success = (now == -want) & (after == want).any(1)
    return success.sum() if kind in (*LENGTHS, "change") else -1


def measure(record, c, truth, owner, k, kind, size, d):
    h, a, r, lo, hi = record
    state = directions(lo, hi)
    chosen = a == truth
    dispute = h != c
    gain = chosen.astype(int) - (h == truth)
    borrowed = a != h
    demand(np.array_equal(gain != 0, borrowed) and not borrowed[:, :24].any(), "borrow")
    ix = np.arange(len(k))
    got = state[:, 24:]
    pre = state[:, 23:-1]
    expired = ((np.maximum.accumulate(got, axis=1) > 0) & (got < 0)).any(1)
    fades = (pre == 1) & (got == 0)
    fades[:, 0] = False
    reported = (borrowed & r)[:, 24 - d : 120 - d]
    shifted = ix[:, None], k[:, None] + np.arange(20)
    start = k + LENGTHS.get(kind, 0)
    restored = ix[:, None], start[:, None] + np.arange(20)
    at = (ix, borrowed.argmax(1))
    take = borrowed.any(1)
    items = [
        got.size,
        (h == truth)[:, 24:].sum(),
        (c == truth)[:, 24:].sum(),
        chosen[:, 24:].sum(),
        (got > 0).sum(),
        (got == 0).sum(),
        (got < 0).sum(),
        borrowed.sum(),
        (gain > 0).sum(),
        (gain < 0).sum(),
        (~dispute & ~chosen)[:, 24:].sum(),
        fades.sum(),
        (fades & reported).sum(),
        expired.sum(),
        (take & ~chosen[at]).sum(),
        *risks(gain, owner, size),
        gain[shifted].sum(),
        gain[restored].sum() if kind in LENGTHS else 0,
        ((np.minimum.accumulate(got, axis=1) < 0) & (got > 0)).any(1).sum(),
        episodes(state, k, kind),
    ]
    demand(len(items) == len(COLS), "width")
    return [int(x) for x in items]


def compare_pair(lookup, c, params, record, truth, error, other, owner, size):
    h, a, *_ = record
    paid = a == truth

    def receive(t, issued):
        return np.where(issued == a[:, t], paid[:, t], other) ^ error[:, t]

    replay = play(lookup, c, receive, *params)
    demand(all(np.array_equal(x, y) for x, y in zip(record, replay, strict=True)), "visible twin")
    h0 = play(lookup, c, receive, params[0])[1]
    base = np.where(h0 == a, paid, other)
    current = np.where(h == a, paid, other)
    direct = paid.astype(int) - current
    net = paid.astype(int) - base
    demand(not net[:, :24].any() and not (net > 0 if other else net < 0).any(), "twin")
    b = [
        paid[:, 24:].sum(),
        base[:, 24:].sum(),
        net.sum(),
        direct.sum(),
        (net - direct).sum(),
        (h != h0).sum(),
        *risks(net, owner, size),
    ]
    demand(len(b) == len(PAIRED), "twin width")
    return [int(x) for x in b], h0


def samples(tag, data):
    x, y, p, w = data
    people, idx = np.unique(p, return_inverse=True)
    g0, count = SCOPE[tag]
    stamp = hashlib.sha256()
    rows = []
    for g, i in product(range(g0, g0 + count), range(20)):
        k = int(np.random.default_rng([25123339, g, i]).integers(40, 61))
        full, y0, order = hard.draw_balanced(x, y, np.random.default_rng([g * 20000 + 200 + i, 56]))
        q = full[:120]
        who = idx[order[:120]]
        goal, reported = branches(y0[:120], k)
        stamp.update(
            bytes([g, i, k])
            + q.astype("<f8").tobytes()
            + who.astype("u1").tobytes()
            + goal.tobytes()
            + reported.tobytes()
        )
        rows.append((q, who, goal, reported, k))
    points, owner, truth, seen, clock = map(np.stack, zip(*rows, strict=True))
    shared = points @ w[:4] + w[4] > 0.5
    return stamp.hexdigest(), len(people), points, shared, owner, truth, seen, clock


def consistency(record, n, k, d):
    for index, part in enumerate(record):
        a = part.reshape(n, 8, 120)
        demand(np.array_equal(a[:, 0], a[:, 7]) and np.array_equal(a[:, 3], a[:, 6]), "twins")
        for j, j2, offset in [(0, 1, 0), (1, 2, 1), (2, 3, 8), (2, 4, 20), (2, 5, 36)]:
            limit = k[:, None] + offset + (0 if index == 2 else d)
            demand(not ((a[:, j] != a[:, j2]) & (np.arange(120) < limit)).any(), "early")


def study(tag, data, prior):
    stamp, size, points, shared, owner, truth, seen, k = samples(tag, data)
    demand(stamp == prior["inputs"], "samples")
    n = len(k)
    c = shared.repeat(8, axis=0)
    flat = seen.reshape(-1, 120)

    def reveal(t, issued):
        return issued == flat[:, t]

    groups = {}
    for d in (1, 4):
        lookup = tuple(x.repeat(8, axis=0) for x in geometry(points, d))
        h0 = play(lookup, c, reveal, d)[1]
        for name, e, w in product(CONTRACTS, (0, 1), (3, 8)):
            key = f"{name}-{e}-{w}-{d}"
            params = (d, name, e, w)
            record = play(lookup, c, reveal, *params)
            h, a, _, low, high = record
            demand(np.array_equal(h, h0) and np.all(low <= high), "realized H")
            if name in ("free", "atmost"):
                demand(not (low > 0).any() and np.array_equal(a, h0), "cannot initiate")
            if name == "unique" and not e:
                demand(np.array_equal(low, high), "decisive")
            consistency(record, n, k, d)
            results = []
            twins = []
            decision = hashlib.sha256()
            for j, kind in enumerate(KINDS):
                sub = tuple(z[j::8] for z in record)
                summary = measure(sub, shared, truth[:, j], owner, k, kind, size, d)
                reference = prior["cases"][kind]["full"]["scores"]
                demand(
                    summary[2] == reference["C"] and (d > 1 or summary[1] == reference["H"]),
                    "archived scores",
                )
                results.append(summary)
                decision.update(np.stack(sub).astype("i1").tobytes())
                if key in CONTROLS:
                    pair = []
                    for alt in (True, False):
                        result, hypothetical = compare_pair(
                            tuple(x[j::8] for x in lookup),
                            shared,
                            params,
                            sub,
                            truth[:, j],
                            truth[:, j] != seen[:, j],
                            alt,
                            owner,
                            size,
                        )
                        pair.append(result)
                        decision.update(hypothetical.astype("u1").tobytes())
                    twins.append(pair)
            groups[key] = dict(cases=results, twins=twins, history=decision.hexdigest())
    return dict(inputs=stamp, count=n, groups=groups)


def count(panels):
    key = PRIMARY
    rows = [(p["count"], p["groups"][key]) for p in panels.values()]
    base = [dict(zip(COLS, x, strict=True)) for _, r in rows for x in r["cases"][:6]]
    return dict(
        gain=sum(v["elected"] > v["H"] for v in base),
        returns=sum(v["return20"] > 0 for v in base),
        personal=sum(v["person_floor"] == 0 for v in base),
        stable=sum(r["cases"][0][COLS.index("expired")] * 20 <= n for n, r in rows),
        timely=sum(x[COLS.index("timely")] * 10 >= n * 9 for n, r in rows for x in r["cases"][2:6]),
        alternate=sum(v[0][PAIRED.index("person_floor")] == 0 for _, r in rows for v in r["twins"][:6]),
    )


def score(har, wisdm):
    folder = ROOT / "research"
    archive = folder / "evidence/shared-return.json"
    demand(digest(folder / "OUTCOME_RANGE_PROTOCOL.md") == PLAN and digest(archive) == PREVIOUS, "inputs")
    demand(
        digest(har) == "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
        and digest(wisdm) == "6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469",
        "archives",
    )
    prior = json.loads(archive.read_bytes())["panels"]
    panels = {}
    for name, data in cohorts(har, wisdm):
        panels[name] = study(name, data, prior[name])
        print(name, count(panels), flush=True)
    demand(set(panels) == set(SCOPE), "scope")
    return dict(
        schema="tfcd.outcome-range.v1",
        protocol=PLAN,
        previous=PREVIOUS,
        primary=PRIMARY,
        worlds=KINDS,
        columns=COLS,
        paired=PAIRED,
        panels=panels,
        checks=count(panels),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "wisdm", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    demand(not args.output.exists(), "output")
    result = score(args.har, args.wisdm)
    with args.output.open("x") as f:
        line = json.dumps(result, sort_keys=True, separators=(",", ":"))
        f.write(
            line.replace(',"cases":', ',\n"cases":')
            .replace('{"cases":', '{\n"cases":')
            .replace(',"twins":', ',\n"twins":')
            + "\n"
        )
