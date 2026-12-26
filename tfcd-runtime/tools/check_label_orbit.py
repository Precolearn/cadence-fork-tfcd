"""Regenerate every assignment by minority location, then verify score paths by prefix sums."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path

import numpy as np
from check_advice_timing import advisory
from check_balanced_origin import reconstruct
from check_cohort_alarm import read
from check_context_lock import ROOT, check, votes
from check_rotating_source import ORIGIN, layout

from tfcd.artifacts import digest

N = 5832
ROW = 2 * N * 19


def alternatives(y, who):
    positions = []
    values = []
    for name in sorted(set(who)):
        ids = np.where(who == name)[0]
        a = list(y[ids])
        check(sorted(a) in ([0, 1], [0, 0, 1], [0, 1, 1]), "mixed labels")
        odd = 1 if sum(a) == 1 else 0
        positions.append(ids[::-1] if odd else ids)
        values.append(odd)
    out = np.zeros((N, 24), dtype="i1")
    mark = np.arange(N)
    for ids, odd in zip(reversed(positions), reversed(values), strict=True):
        out[:, ids] = 1 - odd
        out[np.arange(N), ids[mark % len(ids)]] = odd
        mark = mark // len(ids)
    check(mark.max() == 0 and len({row.tobytes() for row in out}) == N, "unique permutations")
    return out


def certificate(matrix, y, row):
    # Clear all binary denominators by the same power of two. Use Cramer's
    # rule on the scaled normal equations only to determine the sign.
    scale = max(float(z).as_integer_ratio()[1] for r in [*matrix, row] for z in r)
    q = [int(v * scale) for v in row]
    columns = [[int(t * scale) for t in v] for v in matrix.T]
    a = [
        [
            sum(u * v for u, v in zip(g, h, strict=True)) + scale**2 * int(i == j < 4)
            for j, h in enumerate(columns)
        ]
        for i, g in enumerate(columns)
    ]
    rhs = [sum(u * int(v) for u, v in zip(g, y, strict=True)) for g in columns]

    def det(b):
        value = 0
        for p in permutations(range(5)):
            sign = (-1) ** sum(z > w for i, z in enumerate(p) for w in p[i + 1 :])
            for i, j in enumerate(p):
                sign *= b[i][j]
            value += sign
        return value

    d = det(a)
    check(d > 0, "ridge")
    total = 0
    for j in range(5):
        g = [v.copy() for v in a]
        for i in range(5):
            g[i][j] = rhs[i]
        total += q[j] * det(g)
    return int(total * 2 >= d)


def estimate(x, y, u, labels):
    design = np.c_[np.r_[x[:24], u], np.ones(48)]
    matrix = np.vstack([np.eye(5)[:4], design])
    projection = np.linalg.lstsq(matrix, np.eye(52)[:, 4:], rcond=None)[0]
    full = np.c_[np.repeat(y[None, :24], N, axis=0), labels]
    test = np.c_[x[48:], np.ones(632)]
    prediction = (test @ projection @ full.T).T
    result = prediction >= 0.5
    found = np.argwhere(abs(prediction - 0.5) < 1e-10)
    for i, j in found:
        result[i, j] = certificate(design, full[i], test[j])
    return result, len(found)


def prefix(before):
    first = np.zeros((len(before), 1), dtype=np.int16)
    return np.concatenate((first, before.cumsum(axis=1, dtype=np.int16)), axis=1)


def available(diff):
    # Stop on the next step after first falling behind by one.
    running = diff.cumsum(1, dtype=np.int16)
    ok = np.ones(diff.shape, dtype=bool)
    ok[:, 1:] = np.minimum.accumulate(running[:, :-1], axis=1) >= 0
    return ok


def last_reset(err):
    # Track the low or high water mark of the cumulative prediction error.
    sums = prefix(err[:, 36:])
    bound = np.zeros(len(err), dtype=np.int16)
    low = np.ones(len(err), bool)
    edge = np.zeros_like(err[:, 36:], dtype=np.int16)
    for j in range(1, edge.shape[1]):
        here = sums[:, j]
        fire = np.where(low, here - bound, bound - here) >= 8
        replace = fire | np.where(low, here < bound, here > bound)
        bound[replace] = here[replace]
        low ^= fire
        edge[:, j] = np.where(fire, j + 36, edge[:, j - 1])
    return edge


def audit(guess, truth, who, h, r, ready):
    mark = guess == truth
    warm = guess[:, :36].sum(1)
    eligible = ready & (mark[:, :36].sum(1) >= 24) & (warm >= 3) & (warm <= 33)
    result = np.zeros((len(guess), 19), "i1")
    result[:, 0] = eligible
    actual = np.flatnonzero(eligible)
    err = np.where(mark[actual], -1, 1).astype("i1")
    full = prefix(err)
    global_net = full[:, 36:632] - full[:, 12:608]
    edge = last_reset(err)
    take = np.arange(len(err))[:, None]
    for p, label in enumerate(np.unique(who)):
        positions = np.flatnonzero(who == label)
        q = positions[positions >= 36]
        left = np.maximum(q - 64, edge[:, q - 36])
        personal = prefix(err[:, positions])
        own = (
            personal[:, np.searchsorted(positions, q)] - personal[take, np.searchsorted(positions, left)]
        )
        total = global_net[:, q - 36]
        switch = (own >= 2) | ((abs(own) < 2) & (total >= 8))
        retain = (own <= -2) | ((abs(own) < 2) & (total <= -8))
        h_good = (h[q] == truth[q]).astype("i1")
        r_good = (r[q] == truth[q]).astype("i1")
        virtual = np.broadcast_to(h_good, (len(err), len(q))).copy()
        main = err[:, q] < 0
        virtual[switch] = ~main[switch]
        virtual[retain] = main[retain]
        candidate = np.where(available(virtual - h_good), virtual, h_good)
        joined = np.where(available(r_good - candidate), r_good, candidate)
        end = np.where(available(joined - h_good), joined, h_good)
        result[actual, p + 1] = (end - r_good).sum(1)
        result[:, p + 10] = min(0, int((r_good - h_good).cumsum().min()))
        result[actual, p + 10] = prefix(end - h_good).min(1)
    check(result[:, 10:].min() >= -1, "floor")
    return result


def tally(matrix, labels, true):
    same = (labels == true).sum(1)
    centers = np.flatnonzero(same == 24)
    check(len(centers) == 1 and (same % 2 == 0).all(), "reference")
    home = int(centers[0])
    total = matrix[:, 1:10].astype(int).sum(1)
    active = matrix[:, 0] == 1
    chosen = bool(active[home])
    original = total[home]
    rows = []
    for d in range(10):
        member = same == 24 - 2 * d
        wins = np.sum(member & (total < original))
        ties = np.sum(member & (total == original))
        defeats = np.sum(member & (total > original))
        left = active[member].sum()
        right = member.sum() - left
        scores = total[member].sum()
        joint = [left, right, 0, 0] if chosen else [0, 0, left, right]
        rows.append(
            [
                member.sum(),
                left,
                np.count_nonzero(matrix[member, 10:]),
                scores,
                member.sum() * original - scores,
                wins,
                ties,
                defeats,
                *joint,
            ]
        )
    shells = np.array(rows, dtype=np.int64)
    return dict(
        index=home,
        truth=matrix[home].tolist(),
        low=int(total.min()),
        high=int(total.max()),
        total=shells.sum(0).tolist(),
    ), shells


def rollup(report, batches):
    good = True
    for w, label in enumerate(("fixed", "all")):
        data = report["batches"][label]
        for group, entry in zip(batches[w], data, strict=True):
            for i, key in enumerate("UDE"):
                check(group[i].tolist() == entry["source"][key], "radius")
            u, d, e = group[:, :, 4].sum(1).tolist()
            check(entry["numerator"] == [u, d, e, d + e, (d - u) + (e - u)], "contrast")
            good &= d + e > max(0, 2 * u)
    check(good == report["consistent"], "batch gate")


def inspect(job):
    arrays, packet, raw, strict = job
    indices, offers, cuts = packet
    x, y, person = [v[indices] for v in arrays]
    context_totals = {}
    contexts = []
    for active in [False, True]:
        truth = y.astype(int, copy=True)
        if active:
            truth[cuts[0] : cuts[1]] ^= 1
            truth[cuts[2] : cuts[3]] ^= 1
        (_, _), (fallback, _) = votes(x, truth, x[:0], lengths=(48,))
        h = np.array(list(map(int, fallback)))
        ready, r, _ = advisory(x, truth, h, person, x[:48], truth[:48])
        contexts.append((truth[48:], person[48:], h[48:], np.r_[h[48:84], r], ready))
    for j, key in enumerate("UDE"):
        u, v, p = [a[offers[key]] for a in arrays]
        labels = alternatives(v, p)
        guess, count = estimate(x, y, u, labels)
        check(count == strict[j], "precision")
        for part, config in enumerate(contexts):
            expected = np.frombuffer(raw, "i1", count=N * 19, offset=ROW * j + part * N * 19).reshape(
                N, 19
            )
            result = audit(guess, *config)
            check(
                np.array_equal(result, expected),
                "assignment mismatch " + str((key, part, np.sum(result != expected))),
            )
            context_totals[part, key] = tally(result, labels, v)
    return context_totals


def verify(har, folder, workers):
    tape = json.loads((folder / "labels.json").read_bytes())
    check(1 <= workers <= 8, "workers")
    record = json.loads((ROOT / "research/evidence/label-orbit.json").read_bytes())
    check(record["tape"] == tape and len(record["cases"]) == 1620, "published metadata")
    batches = np.zeros((2, 3, 3, 10, 12), dtype=np.int64)
    archive = folder / "counts.gz"
    data = read(har)
    schedule = layout(data)[1]
    arrays = tuple(np.concatenate(p) for p in zip(*data, strict=True))
    total = 0
    trace = hashlib.sha256()
    with gzip.open(archive, "rb") as f, ProcessPoolExecutor(max_workers=workers) as pool:
        for i, role in enumerate(schedule):
            jobs = []
            for j, packet in enumerate(reconstruct((arrays, arrays), i, role[:3], ORIGIN)):
                raw = f.read(3 * ROW)
                check(len(raw) == 3 * ROW, "case")
                trace.update(raw)
                n = 27 * i + 3 * j
                jobs.append((arrays, packet, raw, tape["exact"][n : n + 3]))
            for j, parts in enumerate(pool.map(inspect, jobs)):
                for (w, key), (item, group) in parts.items():
                    label = ("fixed", "all")[w]
                    check(item == record["cases"][f"{label}/{9 * i + j}/{key}"], "assignment totals")
                    batches[w, i // 10, "UDE".index(key)] += group
                    total += item["total"][0]
            print(i, total, flush=True)
        check(not f.read(1) and total == 9447840, "universe")
    check(
        tape
        == dict(
            schema="tfcd.orbit-tape.v1",
            protocol=digest(ROOT / "research/LABEL_ORBIT_PROTOCOL.md"),
            driver=digest(ROOT / "tools/label_orbit.c"),
            parent=digest(ROOT / "research/evidence/rotating-source.json"),
            har=digest(har),
            exact=tape["exact"],
            archive=digest(archive),
            trace=trace.hexdigest(),
        )
        and len(tape["exact"]) == 810,
        "receipt",
    )
    rollup(record, batches)
    print("Verified all 9,447,840 assignments, personal minima, radii and matched contrasts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    verify(args.har, args.folder, args.workers)
