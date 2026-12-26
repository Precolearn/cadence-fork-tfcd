"""Recreate all quotas, streams, paired fits and native transitions without the live selector."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_anchor_return import shifts
from check_cascade_order import passages
from check_cohort_alarm import read
from check_context_lock import ROOT, check, votes
from check_equal_origin import metrics
from check_issued_history import alternate, replay
from check_reference_size import budget, proposal

from tfcd.artifacts import digest, fixture

ORIGIN = 2027021501
ORDER = ["P", "T", "PR", "RP", "C", "W", "M", "Z", "G"]
FIELDS = [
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
]


def partition(data, round_id):
    a, r = divmod(round_id, 7)
    base = np.unique(data[0][2])

    def column(offset):
        return [int(base[i * 7 + (r + offset + i * a) % 7]) for i in range(3)]

    u = column(0) + column(1) + column(3)
    d = column(2) + column(4) + column(5)
    e = np.unique(data[1][2]).tolist()
    check(len(set(u + d + e)) == 27 and len(e) == 9, "pool")
    return u, d, e


def tiles(seq, size):
    out = []
    for _, block in groupby(enumerate(seq), key=lambda pair: pair[1] - pair[0]):
        indexes = [v for i, v in block]
        for i in range(len(indexes) // size):
            out.append(indexes[i * size : (i + 1) * size])
    return out


def streams(data, round_id):
    return reconstruct(data, round_id, partition(data, round_id), ORIGIN)


def reconstruct(data, round_id, pools, origin):
    used = {t: [] for t in "UDE"}
    draws = []
    for k in range(9):
        key = origin + 9 * round_id + k
        donors = {}
        x1, x2, warm, valid = [], [], [], []
        for pos, src in enumerate("UDE"):
            _, y, p = data[int(src == "E")]
            rows = []
            for slot, who in enumerate(pools[pos]):
                shift = (slot + k) % 9
                for label in [0, 1]:
                    ids = np.flatnonzero((y == label) & (p == who)).tolist()
                    allblocks = tiles(ids, 4)
                    g = np.random.default_rng([origin, round_id, who, label])
                    reserve = g.permutation(np.array(allblocks))[k].tolist()
                    m = 1 + int(3 * label <= shift < 3 * label + 3)
                    rows += reserve[1 : m + 1]
                    if src != "U":
                        continue
                    n = 1 + int(3 * label <= ((shift + 3) % 9) < 3 * label + 3)
                    pool = sorted(set(ids) - set(reserve))
                    g = np.random.default_rng([key, who, label, 431])
                    cut = tiles(pool, 4 + n + m)
                    chosen = cut[g.integers(len(cut))]
                    scatter = g.permutation(chosen[1:-1]).tolist()
                    x1 += scatter[:n]
                    x2 += scatter[n : n + m]
                    warm += scatter[-2:]
                    available = sorted(set(pool) - set(chosen))
                    valid += g.permutation(available)[: 34 if shift == 3 + 3 * label else 33].tolist()
            donor = np.asarray(rows)
            demand_quota(y[donor], p[donor])
            donors[src] = donor
            used[src] += rows
        g = np.random.default_rng([key, 329])
        ix = np.concatenate([g.permutation(seq) for seq in (x1, x2, warm, valid)])
        aligned(data[0], ix, donors["U"])
        g = np.random.default_rng([key, 97])
        limits = [int(g.integers(x - 20, x + 21)) for x in [160, 300, 420, 560]]
        draws.append((ix, donors, limits))
    for src, flat in used.items():
        _, y, p = data[int(src == "E")]
        counts = Counter(zip(p[flat].tolist(), y[flat].tolist(), strict=True))
        check(len(set(flat)) == 216 and len(counts) == 18 and set(counts.values()) == {12}, "rotation")
    return draws


def demand_quota(y, p):
    pairs = sorted(
        (int(np.sum(y[p == person] == 0)), int(np.sum(y[p == person] == 1))) for person in np.unique(p)
    )
    check(pairs == [(1, 1)] * 3 + [(1, 2)] * 3 + [(2, 1)] * 3, "quota")


def aligned(group, ix, u):
    _, y, p = group
    check(len(set(ix)) == len(ix) == 680, "duplicate")
    for a, b in ((ix, u), (ix[:84], ix[84:])):
        check(int(np.min(abs(a[:, None] - b))) >= 2, "adjacent or reused")
    for v in [ix[:24], ix[24:48]]:
        demand_quota(y[v], p[v])
    check(set(Counter(zip(y[ix[48:84]], p[ix[48:84]], strict=True)).values()) == {2}, "warm")
    check(np.bincount(y[ix[84:]]).tolist() == [298, 298], "evaluation")


def consult(x, y, h, people, q, v):
    design = np.c_[q, np.ones(len(q))]
    a = np.vstack((np.eye(5)[:4], design))
    coef = np.linalg.lstsq(a, np.r_[np.zeros(4), v], rcond=None)[0]
    pred = (np.c_[x[48:], np.ones(632)] @ coef >= 0.5).astype(int)
    active, _, marks, _ = shifts(pred, y[48:], 8)
    offer = proposal(pred, y[48:], h[48:], people[48:], marks)
    paid, _ = budget(offer, y[84:], people[84:], h[84:], pred[36:], active)
    return h[84:] ^ np.abs(paid), active


def relabel(v, p, key):
    label = v.astype(float)
    offset = np.empty(24, int)
    for person in np.unique(p):
        slots = np.flatnonzero(p == person)
        offset[slots] = np.r_[slots[-1], slots[:-1]]
        label[slots] = v[slots].sum() / len(slots)
    w = v[offset]
    check(int((2 * w - 1) @ (2 * v - 1)) == -12, "cyclic sign")
    return {
        "W": w,
        "M": label,
        "Z": np.ones(24) / 2,
        "G": v[np.random.default_rng([key, 963]).permutation(24)],
    }


def cap_replay(order, r, y, people):
    c = order.copy()
    hits = 0
    values = []
    for who in np.unique(people):
        mask = np.flatnonzero(people == who)
        score = (order[mask] == y[mask]).astype(int) - (r[mask] == y[mask]).astype(int)
        miss = np.flatnonzero(score.cumsum() < 0)
        if len(miss):
            hits += 1
            late = mask[miss[0] + 1 :]
            c[late] = r[late]
            values.append(int(score[miss[0] + 1 :].sum()))
    return c, [hits, sum(values), sum(k for k in values if k > 0), sum(k for k in values if k < 0)]


def rebuild(lib, m, pools, packet, start, world):
    ids, chosen, cuts = packet
    trace = hashlib.sha256()
    for v in (ids, chosen["U"], chosen["D"], chosen["E"], cuts):
        trace.update(np.array(v, dtype="<u4").tobytes())
    x, y, person = [a[ids] for a in pools[0]]
    flip = np.zeros(680, bool)
    if world == "all":
        for a, b in zip(cuts[::2], cuts[1::2], strict=True):
            flip[a:b] = True
    y = y ^ flip
    (k, _), (home, _) = votes(x, y, x[:0], lengths=(48,))
    h, near = (np.array([int(v) for v in seq]) for seq in [home, k])
    raw, _ = replay(lib, m, x, y, h, None, hashlib.sha256())
    truth, local, who = y[84:], h[84:], person[84:]

    def check_action(issued):
        plan = np.r_[raw[60:84, 4].astype(int), issued]
        new, _ = replay(lib, m, x, y, h, plan, trace)
        check(np.array_equal(raw[:84], new[:84]) and np.array_equal(new[60:, 4], plan), "issued actions")

    r, live = consult(x, y, h, person, x[:48], y[:48])
    check_action(r)
    baseline = [int((v == truth).sum()) for v in (local, near[84:], r)]
    values = {}
    cap = {}
    for src in "UDE":
        u, v, p = [b[chosen[src]] for b in pools[int(src == "E")]]
        negatives = relabel(v, p, start)
        ref = {}
        for key in ["P", "T", "W", "M", "Z", "G"]:
            n = 48 if key == "T" else 24
            ref[key] = consult(
                x, y, h, person, np.concatenate((x[:n], u)), np.r_[y[:n], negatives.get(key, v)]
            )
        ordered = None
        for key in ORDER:
            a, ready = ref.get(key, ref["P"])
            enabled = ready and live
            if key in ["P", "T"]:
                act = a
                enabled = ready
            elif key == "C":
                act, cap[src] = cap_replay(ordered, r, truth, who)
            else:
                first, second = (a, r) if key == "PR" else (r, a)
                act = passages(who, local, first, second, truth)[0] if enabled else r
                if key == "RP":
                    ordered = act
            check_action(act)
            trace.update(a.astype(np.uint8).tobytes())
            valid = np.ones(596, bool)

            def subtotal(b, act=act, valid=valid):
                delta = (act == truth).astype(int) - (b == truth).astype(int)
                return metrics(delta, who, valid, flip[84:], cuts[0])

            b = subtotal(r)
            cost = subtotal(local)[5]
            external = int(np.count_nonzero((act != r) & (act != local) & (act == a)))
            row = [b[0], b[3], b[4], cost, b[5], int(b[5] > 1), *b[6:9], b[11], external, int(enabled)]
            check(cost <= 1 if key != "C" else cost <= 2 and b[5] <= 1, "floor")
            values[src + "/" + key] = row
    return dict(scores=baseline, arms=values, cap=cap, trace=trace.hexdigest())


def summary(rows):
    home, near, r = np.array([item["scores"] for item in rows]).sum(axis=0).tolist()
    values = {name: np.asarray([item["arms"][name] for item in rows]) for name in rows[0]["arms"]}
    baseline = {key: data[:, :3].sum(axis=0) for key, data in values.items()}
    baseline["R"] = np.zeros(3, dtype=int)
    e = baseline["E/RP"]
    gaps = {
        k: (e - baseline[k]).tolist()
        for k in ["R", "U/RP", "D/RP", "E/PR", "E/P", "E/T", "E/W", "E/M", "E/Z", "E/G"]
    }
    credit = {s: int(baseline[s + "/RP"][0] - baseline[s + "/G"][0]) for s in "UDE"}
    basic = bool(
        e[0] + r >= max(near, home) and values["E/RP"][:, 3].max() <= 1 and np.any(values["E/RP"][:, 10])
    )
    passed = (
        basic
        and min(v[0] for v in gaps.values()) > 0
        and min(min(v[1:]) for v in gaps.values()) >= 0
        and all(credit["E"] > credit[s] for s in "UD")
    )
    return dict(scores=[home, near, r], gap=gaps, credit=credit, basic=basic, passed=passed, rows=rows)


def verify(har, report):
    data = read(har)
    models = fixture()[0]
    panels = {}
    pairs = Counter()
    own = Counter()
    foreign = Counter()
    with TemporaryDirectory() as work:
        lib = alternate(Path(work))
        for i in range(14):
            u, d, _ = partition(data, i)
            pairs.update((v, w) for v in u for w in d)
            own.update(u)
            foreign.update(d)
            packets = streams(data, i)
            for world in ("fixed", "all"):
                key = f"{i}/{world}"
                rows = []
                for k, packet in enumerate(packets):
                    n = 9 * i + k
                    out = rebuild(lib, models[n % 20], data, packet, ORIGIN + n, world)
                    known = report["cells"][key]["rows"][k]
                    for name in out:
                        check(out[name] == known[name], f"{key}/{k}/{name}")
                    rows.append(out)
                panels[key] = summary(rows)
                check(panels[key] == report["cells"][key], "totals")
                print(key, flush=True)
    check(
        len(own) == 21
        and set(own.values()) == {6}
        and own == foreign
        and len(pairs) == 420
        and Counter(pairs.values()) == {1: 42, 2: 147, 3: 126, 4: 105},
        "coverage",
    )
    check(
        report
        == dict(
            schema="tfcd.balanced-origin.v1",
            parent=digest(ROOT / "research/evidence/cascade-order.json"),
            protocol=digest(ROOT / "research/BALANCED_ORIGIN_PROTOCOL.md"),
            har=digest(har),
            fields=FIELDS,
            cells=panels,
        ),
        "report",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    verify(args.har, json.loads(args.report.read_bytes()))
    print("Verified 420 oriented pairs, protected reserves, matched controls and 7,056 native paths.")
