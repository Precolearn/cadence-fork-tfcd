"""Independent replay using bit sets, a closed sum over suffix starts and event-clock tails."""

import argparse
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from check_validity import ROOT, require, sha


@lru_cache(maxsize=49152)
def crossing(L, positions, rate):
    """A product gains the same exponent for starts between two consecutive hits."""
    mult = 1 + 100000 // rate
    levels = []
    prior = 1
    for t in positions:
        end = 2 << t
        levels.append(end - prior)
        prior = end
        # Start weights grouped by equal powers. Work directly in reverse time.
        value = 0
        exp = mult
        for coeff in reversed(levels):
            value += coeff * exp
            exp *= mult
        if value >= end * (99 * L + t + 1):
            return t
    return -1


def trios(r, a, b, n, w):
    alarm = -1
    undefined = 0
    mask = (1 << w) - 1
    for k in range(n - w + 1):

        def polar(i, j, subset=mask):
            return w - 2 * ((i ^ j) & subset).bit_count()

        u = polar(a, b)
        if u == 0:
            undefined += 1
        elif alarm < 0 and abs(polar(a, r) * polar(b, r)) * 25 < abs(u) * w * 16:
            alarm = k + w - 1
        mask <<= 1
    return alarm, undefined


def inspect(r, a, b, n, budget, p, rho, span):
    # One bit means the channel claims the issued answer was right.
    top = (1 << n) - 1
    joint = (top ^ a) & (top ^ b)
    fresh = r & sum(1 << k for k in range(0, n, span))
    h = p * 1000
    q = (10 - rho) * p**2 + 100 * p * rho
    cells = [
        (top ^ a, r, h),
        (joint, r, q),
        (top, joint & r, q),
        (r, top ^ a, h),
        (r, joint, q),
        (r, joint, h),
        (r, joint, 10 * p * p),
        (fresh, joint, q),
    ]
    when = []
    hits = []
    for take, plus, rate in cells:
        target = take & plus
        hits.clear()
        while target:
            low = target & -target
            hits.append(low.bit_length() - 1)
            target ^= low
        eligible = tuple((take & ((1 << k) - 1)).bit_count() for k in hits)
        j = crossing(budget, eligible, rate)
        when.append(-1 if j < 0 else hits[eligible.index(j)])
    stats = [v.bit_count() for v in (top ^ a, joint, r, fresh, r & (top ^ a), joint & r)]
    for w in (16, 32):
        sig, z = trios(r, a, b, n, w)
        when.append(sig)
        stats.append(z)
    return stats, when


def mask(bits):
    return int.from_bytes(np.packbits(bits, bitorder="little").tobytes(), "little")


def compare(wanted, j, batch, stamp, groups):
    fixed, _, _, _, _, _, partial, hidden = batch
    require(
        [x["world"] for x in (fixed, partial, hidden)] == ["fixed", "stay_partial", "masked"], "ordering"
    )
    group = str(fixed["data"]) + "/" + fixed["arm"]
    w = fixed["warm"]
    L = len(fixed["truth"]) - w
    positions = np.arange(L)
    base = np.array(fixed["local"][w:]) == fixed["truth"][w:]
    shift = np.array(partial["local"][w:]) == partial["truth"][w:]
    hidden_good = np.array(hidden["local"][w:]) == hidden["truth"][w:]
    stuck = (positions >= fixed["cuts"][0] - w) | base
    require(
        fixed["pick"] == hidden["pick"]
        and fixed["local"] == hidden["local"]
        and fixed["truth"] == hidden["reported"],
        "shared observations",
    )
    for step in (1, 4):
        scheduled = positions[positions % step == j % step]
        take = scheduled[scheduled + 4 < L]
        known = stuck.copy()
        known[scheduled] = base[scheduled]
        sources = []
        for mode, raw, said in (
            ("fixed", base, base),
            ("stay_partial", shift, shift),
            ("masked", hidden_good, base),
            ("stuck", base, stuck),
            ("aware", base, known),
        ):
            bad = said != raw
            idx = np.flatnonzero(bad)
            hit = take[bad[take]]
            queried = bool(bad[scheduled].any())
            has = bool(len(idx))
            reached = bool(len(hit))
            common = [
                1,
                len(scheduled),
                len(take),
                int(bad.sum()),
                int(not has),
                int(has and not queried),
                int(queried and not reached),
                int(reached),
            ]
            origin = int(idx[0]) if has else L + 2
            ready = int(hit[0]) + 5 if reached else L + 2
            sources.append((mode, mask(raw[take]), mask(said[take]), common, origin, ready))
        demand_n = len(take)
        for span in (1, 4):
            rng = np.random.Generator(np.random.PCG64([261226131, j, step, span]))
            stream = rng.integers(0, 10000, 360).reshape(120, 3)[np.arange(demand_n) // span].T
            for p in (1, 5):
                x = stream[0] < 100 * p
                y = stream[1] < 100 * p
                for rho in (0, 3, 6, 10):
                    b = x & (stream[2] < rho * 1000) | y & (stream[2] >= rho * 1000)
                    e1, e2 = mask(x), mask(b)
                    for mode, good, said, fields, origin, ready in sources:
                        key = f"{group}/{step}/{span}/{p}/{rho}/{mode}"
                        if key not in groups:
                            require(key in wanted, "key")
                            groups[key] = np.zeros((12, 9), dtype=np.int64)
                        total = groups[key]
                        total[0, :8] += fields
                        a_good = good ^ e1
                        b_good = good ^ e2
                        counts, when = inspect(
                            said, a_good, b_good, demand_n, len(scheduled), p, rho, span
                        )
                        packed = bytes(
                            3 ^ (((said >> k & 1) << 2) | ((a_good >> k & 1) << 1) | (b_good >> k & 1))
                            for k in range(demand_n)
                        )
                        stamp.update(packed + bytes(t + 1 for t in when))
                        total[1, :8] += counts
                        for row, z in enumerate(when, start=2):
                            if z < 0:
                                if origin <= L:
                                    total[row, 8] += 1
                                continue
                            t = int(take[z]) + 5
                            total[row, 0] += 1
                            if t < origin:
                                total[row, 1 if origin > L else 2] += 1
                            elif t < ready:
                                total[row, 3] += 1
                            else:
                                elapsed = t - origin + 1
                                total[row, 4:8] += [
                                    elapsed <= 8,
                                    elapsed <= 16,
                                    elapsed <= 32,
                                    elapsed > 32,
                                ]


def finite(n, span, rate):
    draws = n // span
    weights = [1]
    for _ in range(draws):
        weights = [
            (100000 - rate) * a + rate * b for a, b in zip([*weights, 0], [0, *weights], strict=True)
        ]
    bad = sum(mass for k, mass in enumerate(weights) if crossing(n, tuple(range(k * span)), rate) >= 0)
    if n != 16:
        return [bad]
    counted = Counter()
    for code in range(1 << draws):
        pos = tuple(k for k in range(n) if code >> (k // span) & 1)
        thin = pos[::span]
        counted[
            code.bit_count(),
            crossing(n, pos, rate) >= 0,
            crossing(n, tuple(x // span for x in thin), rate) >= 0,
        ] += 1
    extra = [0, 0]
    for (k, p, f), v in counted.items():
        prob = v * rate**k * (100000 - rate) ** (draws - k)
        extra[0] += p * prob
        extra[1] += f * prob
    return [bad, *extra]


def verify(path, out):
    result = json.loads(out.read_bytes())
    require(
        sha(path) == result["events"]
        and sha(ROOT / "research/REPORTED_PASS_PROTOCOL.md") == result["protocol"],
        "inputs",
    )
    require(result["rules"] == ["N", "D", "J", "S", "P", "U", "I", "F", "T16", "T32"], "order")
    data = result["groups"]
    found = {}
    stamp = hashlib.sha256()
    with path.open("rb") as f:
        for j in range(2208):
            compare(data, j, [json.loads(next(f)) for _ in range(8)], stamp, found)
            if (j + 1) % 512 == 0:
                print(j + 1, flush=True)
        require(not f.read(1), "input length")
    require(
        stamp.hexdigest() == result["trace"] and data.keys() == found.keys() and len(data) == 1280,
        "trace",
    )
    grades = {}
    for key, t in found.items():
        expected = [t[0, :8].tolist(), t[1, :8].tolist(), *t[2:].tolist()]
        require(data[key] == expected, key)
        stride = key.split("/")[3]
        name = key.split("/")[-1]
        require(
            sum(t[0, 4:]) == t[0, 0] and np.all(t[2:, 0] == t[2:, 1:4].sum(1) + t[2:, 6] + t[2:, 7]),
            "partitions",
        )
        if name == "aware":
            require(
                t[0, 7] == 0 and np.array_equal(t[2:, 0], found[key[:-5] + "fixed"][2:, 0]), "adaptive"
            )
            continue
        for label, k in (("P", 6), ("F", 9)):
            if stride == "1" and label == "F":
                continue
            grade = grades.setdefault(label + "/" + stride, dict(false=[], power=[], joint=[]))
            need = int(t[0, 0] - t[0, 4])
            if name in ("masked", "stuck"):
                grade["power"].append(need > 0 and t[k, 6] >= (need * 3 + 3) // 4)
                grade["joint"].append(t[k, 6] >= t[4, 6])
            else:
                grade["false"].append(t[k, 0] <= t[0, 0] // 50)
    outgrades = {k: {a: [sum(map(int, v)), len(v)] for a, v in row.items()} for k, row in grades.items()}
    require(
        result["tests"] == outgrades
        and result["advance"] == all(all(v) for g in grades.values() for v in g.values()),
        "verdict",
    )
    require(len(result["exact"]) == 48, "exact")
    for key, v in result["exact"].items():
        p, rho, n, s = map(int, key.split("/"))
        q = (10 - rho) * p * p + rho * 100 * p
        require(v == [100000 ** (n // s), finite(n, s, 1000 * p)[0], *finite(n, s, q)], "finite " + key)
    require(sha(out) == sha(ROOT / "research/evidence/reported-pass.json"), "score digest")
    print("Verified 2,208 environments, 353,280 channel paths, ten monitors and 48 exact controls.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("events", type=Path)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    verify(args.events, args.result)
