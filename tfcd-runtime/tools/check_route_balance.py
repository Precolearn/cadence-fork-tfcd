"""Independently grade per-route credit via isolated per-route, per-person histories."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_anchor_return import shifts
from check_cohort_alarm import controls, original, packet, read
from check_context_lock import ROOT, check

from tfcd.artifacts import digest, fixture
from tfcd.session import native

KEYS = [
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
]
MODES = ["mixed", "streak", "continuous", "all", "individual", "alarm", "fixed", "oracle", "window"]


def ranks(index, users, route, success, cuts):
    """Save action thresholds for each observation before using that observation."""
    states = defaultdict(lambda: [0, 0])
    floor = [0] * len(index)
    for k in index:
        key = (users[k], route[k], cuts[k])
        shares = (None, route[k], cuts[k])
        n, v = states[key]
        m, w = states[shares]
        # Separate integer inequalities. 1000 units per observation.
        joint = (v * (m + 4000) + 4000 * (w + 2000), (n + 4000) * (m + 4000))
        grade = []
        for a, b in (joint, (v + 2000, n + 4000), (w + 2000, m + 4000)):
            grade.append(int(100 * a > 55 * b) + int(100 * a > 65 * b))
        floor[k] = grade
        for group, retain in ((key, 9), (shares, 49)):
            size, win = states[group]
            states[group] = [
                size - ((size + retain) // (retain + 1)) + 1000,
                win - ((win + retain) // (retain + 1)) + success[k] * 1000,
            ]
    return floor


def criteria(x, h, y, people, alarms, sign, oracle):
    x, h, y, people = (np.asarray(v, dtype=int) for v in (x, h, y, people))
    path = (x == h).astype(int)
    win = (h != y).astype(int)
    ks = range(len(h))
    segment = np.searchsorted(alarms, np.arange(len(h)) + 24, side="right").tolist()
    by_user = people.tolist()
    lane = path.tolist()
    on = win.tolist()
    reset = np.array(ranks(ks, by_user, lane, on, segment))
    steady = np.array(ranks(ks, by_user, lane, on, [0] * len(h)))
    streak = np.zeros(len(h), dtype=int)
    own = np.zeros(len(h), dtype=int)
    swing = (x != y).astype(int) * 2 - 1
    prefix = np.r_[0, swing.cumsum()]
    for p in np.unique(people):
        seen = np.flatnonzero(people == p)
        ps = np.r_[0, swing[seen].cumsum()]
        own[seen] = ps[:-1] - ps[np.searchsorted(seen, seen - 64)]
        for r in range(2):
            entries = seen[path[seen] == r]
            for back in (1, 2):
                streak[entries[back:]] += np.prod(
                    [win[entries[back - j : len(entries) - j]] for j in range(1, back + 1)], axis=0
                )
    g = prefix[:-1] - prefix[np.maximum(0, np.arange(len(h)) - 24)]
    direction = np.where(abs(own) >= 2, np.sign(own), np.where(abs(g) >= 8, np.sign(g), 0))
    return dict(
        mixed=reset[36:, 0],
        streak=streak[36:],
        continuous=steady[36:, 0],
        all=reset[36:, 2],
        individual=reset[36:, 1],
        alarm=2 * (path[36:] == sign),
        fixed=2 * (path[36:] == 0),
        oracle=2 * (path[36:] == oracle),
        window=2 * (direction[36:] == 2 * path[36:] - 1),
    )


def debit(criteria, home, y, who, ok):
    result = np.zeros(len(y), dtype=int)
    if ok:
        for p in np.unique(who):
            wealth = 1
            for i in np.flatnonzero(who == p):
                if wealth == 0:
                    break
                if criteria[i] >= (1 if wealth > 1 else 2):
                    result[i] = 1 if home[i] != y[i] else -1
                    wealth += result[i]
    return result


def assess(gain, a, h, y, who, member, flip, cuts):
    starts = np.searchsorted(cuts, np.arange(len(gain)) + 60, side="right")
    end = both = 0
    lowest = deep = 0
    for p in np.unique(who):
        seen = np.flatnonzero(who == p)
        total = gain[seen].cumsum()
        lowest = min(lowest, int(total.min()))
        end += int(total[-1] < 0)
        along = starts[seen]
        prev = np.r_[0, total[:-1]]
        positions = np.searchsorted(along, along)
        deep = min(deep, int((total - prev[positions]).min()))
    check(lowest >= -1, "floor")
    after = member & (starts > 0)
    v = a != h
    both = np.count_nonzero((~v) & (h != y))
    return list(
        map(
            int,
            [
                abs(gain).sum(),
                gain.sum(),
                gain[member].sum(),
                gain[~member].sum(),
                gain[after].sum(),
                gain[flip].sum(),
                gain[v].sum(),
                gain[~v].sum(),
                end,
                -lowest,
                -deep,
                len(np.unique(who)),
                both,
                abs(gain[after]).sum(),
                (gain == 1).sum(),
                (gain == -1).sum(),
            ],
        )
    )


def panel(lib, models, draws, side, w):
    mark = hashlib.sha256()
    values = {name: [] for name in MODES}
    home = near = 0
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
        tests = criteria(guess, h[24:], y[24:], who[24:], ticks, pose, changed[60:])
        for name in MODES:
            gains = debit(tests[name], h[60:], y[60:], who[60:], armed)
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
    return dict(trace=mark.hexdigest(), home=home, knn=near, methods=records, primary=values["mixed"])


def verify(har, report):
    groups = read(har)
    models, _, _ = fixture()
    cells = {}
    with TemporaryDirectory() as folder:
        lib = native(compile_variant(Path(folder), "native"))
        for start in range(2026122601, 2026122901, 100):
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
            schema="tfcd.route-balance.v1",
            protocol=digest(ROOT / "research/ROUTE_BALANCE_PROTOCOL.md"),
            parent=digest(ROOT / "research/evidence/cohort-alarm.json"),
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
        "Verified all native streams, joint and personal routes, choices, ceilings and subgroup outcomes."
    )
