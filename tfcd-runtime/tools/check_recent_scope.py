"""Rebuild native choices and retention clocks from indexed prefix tables."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_anchor_return import shifts
from check_cohort_alarm import controls, original, packet, read
from check_context_lock import ROOT, check
from check_route_balance import KEYS, assess, debit

from tfcd.artifacts import digest, fixture
from tfcd.session import native

MODES = ["cut", "window", "alarm", "both", "group", "clock", "prefer", "assist", "fit", "agree"]
TEST = [2026123001, 2026123101, 2027010101]


def joint(who, bad):
    # Divide all likelihoods by the all-flipped term. Compare exact powers of four.
    score = Counter()
    for p, b in zip(who, bad, strict=True):
        score[p] += 1 if b else -1
    r = sum(score.values())
    base = sum(max(0, v) for v in score.values())
    num = math.prod(1 + 4 ** abs(v) for v in score.values())
    return r > 0 and num < (2 ** len(score)) * (4**base)


def signed(p, g):
    return np.where(abs(p) >= 2, np.sign(p), np.where(abs(g) >= 8, np.sign(g), 0))


def plans(a, h, p, y, cuts, pose):
    n = len(y)
    tm = np.arange(36, n)
    direction = 2 * np.asarray(pose, dtype=int) - 1
    e = a != y
    inc = e.astype(int) * 2 - 1
    stop = np.maximum.accumulate(np.where(np.isin(tm + 24, cuts), tm, 0))
    calendar = np.where(tm >= 100, 36 + 64 * ((tm - 36) // 64), 0)
    sums = np.r_[0, inc.cumsum()]
    z = sums[tm] - sums[tm - 24]
    short = sums[tm] - sums[np.maximum(tm - 24, stop)]
    use = direction > 0
    overriding = use & (z >= 8)
    likely = np.asarray(
        [ok and joint(p[t - 24 : t], e[t - 24 : t]) for t, ok in zip(tm, use, strict=True)]
    )
    ids = np.searchsorted(np.unique(p), p)
    table = np.zeros((int(ids.max()) + 1, n + 1), dtype=int)
    table[ids, np.arange(1, n + 1)] = inc
    table = np.cumsum(table, axis=1)
    ix = ids[36:]
    high = table[ix, tm]

    def local(s):
        return high - table[ix, np.maximum(np.maximum(tm - 64, s), 0)]

    def episode(v):
        return np.maximum.accumulate(np.where(v != np.r_[False, v[:-1]], tm, 0))

    part = local(0)
    clipped = local(stop)
    w = signed(part, z)
    rules = dict(
        cut=signed(clipped, z),
        window=w,
        alarm=direction,
        both=signed(clipped, short),
        group=signed(part, short),
        clock=signed(local(calendar), z),
        prefer=np.where(overriding, 1, w),
        assist=np.where(overriding, 1, signed(local(episode(overriding)), z)),
        fit=np.where(likely, 1, signed(local(episode(likely)), z)),
        agree=signed(clipped, np.where(z * direction < 0, 0, z)),
    )
    return {name: np.where(r == 0, h[36:], a[36:] ^ (r == 1)) for name, r in rules.items()}


def panel(lib, models, draws, side, w):
    mark = hashlib.sha256()
    values = {name: [] for name in MODES}
    home = near = starts = 0
    for model, (cuts, streams) in zip(models, draws, strict=True):
        x, base, who, order = streams[side]
        n = {"fixed": 0, "one": 1, "minor": len(order) // 2, "all": len(order)}[w]
        in_set = np.isin(who, order[:n])
        changed = in_set & (np.searchsorted(cuts, np.arange(len(x)), side="right") % 2 == 1)
        y = base ^ changed
        _, h, k = original(lib, model, x, y)
        home += int(np.sum(h[60:] == y[60:]))
        near += int(np.sum(k[60:] == y[60:]))
        guess = controls(streams[1 - side], x)[0]
        armed, _, ticks, pose = shifts(guess, y[24:], 8)
        for trace in (who, y, guess, h, k, changed[60:]):
            mark.update(trace.astype("u1").tobytes())
        tests = plans(guess, h[24:], who[24:], y[24:], ticks, pose)
        starts += int(armed)
        for name in MODES:
            mark.update(tests[name].astype("u1").tobytes())
            gains = debit(2 * (tests[name] != h[60:]), h[60:], y[60:], who[60:], armed)
            mark.update(abs(gains).astype("u1").tobytes())
            values[name].append(
                assess(gains, guess[36:], h[60:], y[60:], who[60:], in_set[60:], changed[60:], cuts)
            )
    records = {}
    for name, a in values.items():
        totals = np.sum(a, axis=0)
        totals[9:11] = np.max(a, axis=0)[9:11]
        ok = bool(home + totals[1] >= max(home, near))
        records[name] = dict(
            zip(KEYS, map(int, totals), strict=True),
            scores_ok=ok,
            passed=bool(ok and totals[0] and totals[9] <= 1 and min(totals[2:6]) >= 0),
        )
    return dict(
        trace=mark.hexdigest(), armed=starts, home=home, knn=near, methods=records, primary=values["cut"]
    )


def verify(har, report):
    groups = read(har)
    models, _, _ = fixture()
    cells = {}
    with TemporaryDirectory() as folder:
        lib = native(compile_variant(Path(folder), "native"))
        for start in (*range(2026122601, 2026122901, 100), *TEST):
            draws = [packet(groups, start + i) for i in range(20)]
            for side, tag in enumerate(("train", "test")):
                for w in ("fixed", "all", "one", "minor"):
                    key = f"{start}/{tag}/{w}"
                    out = panel(lib, models, draws, side, w)
                    for k in out:
                        check(out[k] == report["cells"][key][k], key + "/" + k)
                    cells[key] = out
                    print(key, flush=True)
    check(
        report
        == dict(
            schema="tfcd.recent-scope.v1",
            test=TEST,
            protocol=digest(ROOT / "research/RECENT_SCOPE_PROTOCOL.md"),
            parent=digest(ROOT / "research/evidence/route-balance.json"),
            har=digest(har),
            fields=KEYS,
            cells=cells,
        ),
        "all fields",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    verify(args.har, json.loads(args.result.read_bytes()))
    print(
        "Verified all retention windows, mixture likelihoods, native actions and full subgroup accounting."
    )
