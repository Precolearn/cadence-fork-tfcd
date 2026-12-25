"""Replay every matched pair with repeated minimum extraction and explicit damaged words."""

import argparse
import hashlib
import json
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
from check_validity import ROOT, require, sha
from check_window_identity import read_archive

PLAN = "15a85c4f8eeb6b9c7d4fec2b1ef8e518434aecd746007f696d6a378d17461505"
PRIOR = "bcdb6247a804b6217cad8fc27bb3f9047a44886b3d9b6076e76381d5c75e15d2"
KEYS = ("bounded", "open", "uncorrected", "one_transition", "either")


def claims(bits):
    """Exact distance to 0*1* or 1*0* over all prefixes, counting errors explicitly."""
    counts = np.cumsum(bits, dtype=int, axis=-1)
    zeros = np.arange(1, bits.shape[-1] + 1) - counts
    a = np.minimum.accumulate(counts - zeros, axis=-1)
    b = np.minimum.accumulate(zeros - counts, axis=-1)
    return np.minimum(zeros + np.minimum(0, a), counts + np.minimum(0, b))


def pick(matrix, b):
    part = matrix.shape[0] - b
    rect = matrix[:part, part:].copy()
    require(0 < part < matrix.shape[0], "width")
    selected = []
    for _ in range(min(part, b)):
        left, right = divmod(int(np.argmin(rect)), b)
        selected.append((left, part + right))
        rect[left, :] = np.inf
        rect[:, right] = np.inf
    return np.array(selected).T


@lru_cache(maxsize=43)
def accept(m):
    return np.array([3200 * sum(comb(m, t) for t in range(j, m + 1)) <= 1 << m for j in range(m + 1)])


def rebuild(pos, ys):
    size = len(pos)
    bits = np.repeat(ys[:, None, :], size + 1, axis=1).astype("u1")
    for j in range(size):
        bits[:, j, j] = 1 - bits[:, j, j]
    table = np.full((5, len(ys), size + 1), size, dtype="u1")
    gaps = claims(bits)
    cover = np.zeros(size, dtype="u1")
    delta = pos[:, None] - pos
    d = sum(delta[:, :, j] ** 2 for j in range(4))
    x = sorted(d[u, v] for v in range(40) for u in range(v))
    bound = (x[97] * 5 + x[98] * 3) / 8
    for n in range(size - 1, 40, -1):
        table[3, gaps[..., n - 1] >= 2] = n
        for width in (42, 28):
            if width >= n:
                continue
            p, q = pick(d[:n, :n], width)
            mask = d[p, q] <= bound
            valid = p[mask].size
            cover[n] = max(int(cover[n]), valid)
            disagree = bits[:, :, p] != bits[:, :, q]
            for key, sub in ((0, disagree[:, :, mask]), (1, disagree)):
                m = sub.shape[-1]
                counts = sub.sum(2, dtype=int)
                test = accept(m)
                table[key, test[np.maximum(0, counts - 1)]] = n
                if key == 0:
                    table[2, test[counts]] = n
    table[4] = np.where(table[3] < table[0], table[3], table[0])
    return table, cover


def exhaustive(y, k):
    n = k + 42
    i = np.arange(n)
    changed = y[:n] ^ (i >= k)
    templates = i[None, :] >= np.arange(n + 1)[:, None]
    counts = (templates != changed).sum(1)
    return int(min(counts.min(), n - counts.max()))


def row_for(x, y, k, source_order, wire):
    receipts = np.array([y, y ^ (np.arange(len(y)) >= k)], dtype="u1")
    table, coverage = rebuild(x, receipts)
    for value in (x.astype("<f8"), receipts, table, coverage):
        wire.update(value.tobytes())
    moves = [j for j in range(1, len(y)) if y[j] != y[j - 1]]
    distance = exhaustive(y, k)
    row = [k, len(moves), max(coverage[k + 1 : k + 43]), distance, k in moves]
    for stable, inverted in table:
        row.extend((stable[-1], stable[k], min(stable), inverted[-1], min(inverted), max(inverted)))
    if source_order:
        all_d = [exhaustive(y, n) for n in range(40, 78)]
        wire.update(bytes(all_d))
        row.extend(
            [all_d.count(i) for i in range(3)]
            + [sum(t > 2 for t in all_d), len(set(moves) & set(range(40, 78)))]
        )
    return list(map(int, row))


def collect(rows):
    all_cuts = [] if len(rows[0]) == 35 else [sum(r[j] for r in rows) for j in range(35, 40)]
    facts = dict(
        stable=sum(r[1] == 0 for r in rows),
        single=sum(r[1] == 1 for r in rows),
        multiple=sum(r[1] > 1 for r in rows),
        aligned=sum(r[4] for r in rows),
        support13=sum(r[2] > 12 for r in rows),
        support14=sum(r[2] > 13 for r in rows),
        support16=sum(r[2] > 15 for r in rows),
        support20=sum(r[2] > 19 for r in rows),
        distances=[sum(min(r[3], 3) == i for r in rows) for i in range(4)],
        all_cuts=all_cuts,
    )
    results = {}
    for idx, name in enumerate(KEYS):
        stats = dict(
            fixed=0,
            fault=0,
            possible_false=0,
            timely=0,
            always_timely=0,
            premature=0,
            delays=[0] * 4,
            both=0,
        )
        for row in rows:
            cut = row[0]
            a, b, c, d, e, f = row[5 + 6 * idx : 11 + 6 * idx]
            hit = cut < e and f - cut in range(1, 43)
            stats["fixed"] += int(a != 120)
            stats["fault"] += int(b != 120)
            stats["possible_false"] += int(c != 120)
            stats["timely"] += int(d - cut in range(1, 43))
            stats["always_timely"] += int(hit)
            stats["premature"] += int(e <= cut)
            stats["both"] += int(hit and c == 120)
            for j, delay in enumerate([14, 28, 35, 42]):
                stats["delays"][j] += int(hit and f - cut <= delay)
        results[name] = stats
    return dict(distribution=facts, rows=rows, scores=results)


def verify(wisdm, report):
    prior = ROOT / "research/evidence/tree-alarm.json"
    require(sha(prior) == PRIOR and sha(ROOT / "research/PAIR_SUPPORT_PROTOCOL.md") == PLAN, "selection")
    source = json.loads(prior.read_bytes())["trace"]["selection"]["wisdm"]
    require(sha(wisdm) == source, "input hash")
    data = read_archive(wisdm)
    wire = hashlib.sha256()
    panels = {}
    n = 0
    good = []
    for device in ("phone", "watch"):
        (x, y, p, take), _ = data[device]
        panels[device] = {}
        for name, lo, hi in (("review", 1600, 1630), ("pilot", 1630, 1651)):
            source_x = x[((p < lo) | (p >= hi)) & take]
            pts = (x - source_x.mean(0)) / source_x.std(0)
            rows = {"original": [], "shuffled": []}
            for i in range(lo, hi):
                ids = np.where(take & (p == i))[0][:120]
                require(len(ids) == 120, "120 required")
                k = 59 if i >= 1630 else int(np.random.default_rng((25123219, i)).integers(38)) + 40
                shuffle = np.random.default_rng((25122931, i)).permutation(120)
                rows["original"].append(row_for(pts[ids], y[ids], k, True, wire))
                rows["shuffled"].append(row_for(pts[ids[shuffle]], y[ids[shuffle]], k, False, wire))
                n += 2
            group = {style: collect(v) for style, v in rows.items()}
            panels[device][name] = group
            if lo == 1600:
                raw = group["original"]["rows"]
                good.append(
                    sum(r[7] != 120 for r in raw) < 2
                    and sum(r[0] < r[9] and r[10] <= r[0] + 42 for r in raw) > 28
                )
            print(device, name, n, flush=True)
    answer = dict(
        schema="tfcd.pair-support.v1",
        wisdm=source,
        protocol=PLAN,
        prior=PRIOR,
        panels=panels,
        clocks=wire.hexdigest(),
        passed=all(good),
    )
    require(json.loads(report.read_bytes()) == answer and n == 204, "pair support results")
    print("Verified 204 orders, 49,368 receipt scenarios and 3,876 cut placements.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wisdm", type=Path)
    p.add_argument("report", type=Path)
    verify(**vars(p.parse_args()))
