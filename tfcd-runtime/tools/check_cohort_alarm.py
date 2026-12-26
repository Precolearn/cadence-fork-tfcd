"""Reconstruct group exchange, withheld changes and budgeted actions independently."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from capacity_build import compile_variant
from check_anchor_return import shifts
from check_context_lock import ROOT, bank, check, votes
from check_expiry import Host
from check_frozen_context import weighted

from tfcd.artifacts import digest, fixture
from tfcd.session import native

FIELDS = [
    "armed",
    "calibration",
    "flips",
    "alarm_runs",
    "exact",
    "timely",
    "longest",
    "net",
    "tried",
    "changed",
    "unchanged",
    "down",
    "worst",
    "wrong_scope",
    "corrected",
    "damaged",
]
MODES = ["shared", "own", "shared_hot", "own_hot", "still", "open", "pool", "slow"]


def read(har):
    loaded = bank(har)
    groups = []
    with ZipFile(har) as z, ZipFile(io.BytesIO(z.read("UCI HAR Dataset.zip"))) as raw:
        for label, (feat, codes) in zip(("train", "test"), loaded, strict=True):
            base = "UCI HAR Dataset/" + label + "/"
            ids = np.asarray(raw.read(base + "subject_" + label + ".txt").split(), dtype=int)
            outcomes = np.asarray(raw.read(base + "y_" + label + ".txt").split(), dtype=int)
            check(np.array_equal(outcomes, codes + 1), "label alignment")
            keep = (outcomes == 4) | (outcomes == 5)
            groups.append((feat[keep], outcomes[keep] - 4, ids[keep]))
    check(
        not set(groups[0][2]) & set(groups[1][2]) and [len(set(g[2])) for g in groups] == [21, 9],
        "owner sides",
    )
    return groups


def packet(pools, key):
    timing = np.random.default_rng([key, 97])
    windows = [int(timing.integers(t - 20, t + 21)) for t in (160, 300, 420, 560)]
    streams = []
    for j, (x, y, p) in enumerate(pools):
        r = np.random.default_rng([key, 55 + j])
        idx = r.permutation(
            np.hstack([r.choice(np.flatnonzero(y == b), 340, replace=False) for b in range(2)])
        )
        group = timing.permutation(np.unique(p))
        check(len(np.unique(idx)) == 680, "draw")
        streams.append((x[idx], y[idx], p[idx], group))
    return windows, streams


def controls(training, x):
    m = training[0][:24]
    y = training[1][:24]
    matrix = np.column_stack([m, np.ones(24)])
    coef = np.linalg.lstsq(np.vstack([matrix, np.eye(5)[:4]]), np.r_[y, np.zeros(4)], rcond=None)[0]
    line = x[24:] @ coef[:4] + coef[4] >= 0.5

    def direction(a):
        return a / np.sqrt(np.sum(a * a, axis=1))[:, None]

    hot = weighted(direction(m), y, direction(x[24:]), np.arange(24))
    return line.astype(int), hot.astype(int)


def original(lib, m, x, y):
    host = Host(lib, m, x, y)
    prev = None
    pred = []
    local = []
    for i in range(680):
        host.next(i, prev, "timely")
        prev = int(host.frame[11])
        pred.append(prev)
        local.append(int(host.frame[10]))
    (near, _), (fallback, _) = votes(x, y, x[:0], lengths=(48,))
    check("".join(map(str, local)) == fallback, "real fallback")
    return np.array(pred), np.array(local), np.array(list(near), dtype=int)


def intervention(mode, guess, y, h, ids, scope, flip, windows, all_changed, mark):
    ok, correct, bells, pose = shifts(guess, y[24:], 14 if mode == "slow" else 8)
    if mode == "still":
        bells = []
        pose = np.zeros(620, dtype=int)
    v = guess[36:] ^ pose if ok else h[60:]
    gross = (v == y[60:]).astype(int) - (h[60:] == y[60:]).astype(int)
    applied = gross.copy()
    charge = np.zeros(620, dtype=int) if mode == "pool" else ids[60:]
    if mode != "open":
        for key in np.unique(charge):
            rows = np.flatnonzero(charge == key)
            hit = np.flatnonzero(gross[rows].cumsum() < 0)
            if hit.size:
                applied[rows[hit[0] + 1 :]] = 0
    # The floor is always measured on real people, even for pooled spending.
    minima = [min(0, int(applied[ids[60:] == key].cumsum().min())) for key in np.unique(ids[60:])]
    mark.update(pose.astype("u1").tobytes())
    mark.update((applied + 1).astype("u1").tobytes())
    expected = windows if all_changed else []
    delays = []
    for i, at in enumerate(expected):
        suitable = [x - at for j, x in enumerate(bells) if i % 2 == j % 2 and 0 < x - at <= 42]
        if suitable:
            delays.append(min(suitable))
    good = bool(ok) and len(bells) == len(delays) == len(expected)
    vmask = scope[60:]
    over = int(np.sum((pose == 1) & ~flip[60:]))
    return bells, list(
        map(
            int,
            [
                ok,
                correct,
                len(bells),
                bool(bells),
                good,
                len(delays),
                max(delays, default=0),
                applied.sum(),
                np.count_nonzero(applied),
                applied[vmask].sum(),
                applied[~vmask].sum(),
                np.count_nonzero(minima),
                -min(minima),
                over,
                (applied == 1).sum(),
                (applied == -1).sum(),
            ],
        )
    )


def panel(lib, models, samples, side, world):
    mark = hashlib.sha256()
    details = []
    rows = {k: [] for k in MODES}
    for model, (cuts, pair) in zip(models, samples, strict=True):
        x, base, users, order = pair[side]
        n = {"one": 1, "minor": len(order) // 2, "all": len(order), "fixed": 0}[world]
        members = np.isin(users, order[:n])
        flip = members & (np.searchsorted(cuts, np.arange(len(base)), side="right") % 2 == 1)
        y = base ^ flip
        d, h, k = original(lib, model, x, y)
        total = [int(np.sum(a[60:] == y[60:])) for a in (d, h, k)]
        line, hot = controls(pair[1 - side], x)
        own, local = controls(pair[side], x)
        for a in (users, members, y, d, h, k, line, own, hot, local):
            mark.update(a.astype("u1").tobytes())
        for mode in MODES:
            ref = {"own": own, "shared_hot": hot, "own_hot": local}.get(mode, line)
            ticks, values = intervention(
                mode, ref, y, h, users, members, flip, cuts, world == "all", mark
            )
            rows[mode].append(values)
            if mode == "shared":
                details.append([cuts, ticks, total, values])
    default, home, knn = map(sum, zip(*(r[2] for r in details), strict=True))
    data = {}
    for k, values in rows.items():
        data[k] = {
            name: (max if name in ("worst", "longest") else sum)(v)
            for name, v in zip(FIELDS, zip(*values, strict=True), strict=True)
        }
    g = data["shared"]
    score = home + g["net"]
    passed = score >= home and score >= knn
    return dict(
        trace=mark.hexdigest(),
        default=default,
        home=home,
        knn=knn,
        methods=data,
        pairs=details,
        scores_ok=passed,
        passed=passed and g["exact"] == 20 and g["worst"] <= 1,
    )


def verify(har, report):
    groups = read(har)
    models, _, _ = fixture()
    cells = {}
    with TemporaryDirectory() as tmp:
        lib = native(compile_variant(Path(tmp), "native"))
        for start in range(2026122601, 2026122901, 100):
            samples = [packet(groups, start + i) for i in range(20)]
            for side, name in enumerate(("train", "test")):
                for world in ("fixed", "all", "one", "minor"):
                    label = f"{start}/{name}/{world}"
                    got = panel(lib, models, samples, side, world)
                    for key in got:
                        check(report["cells"][label][key] == got[key], label + "/" + key)
                    cells[label] = got
                    print(label, flush=True)
    check(
        report
        == dict(
            schema="tfcd.cohort-alarm.v1",
            protocol=digest(ROOT / "research/COHORT_ALARM_PROTOCOL.md"),
            parent=digest(ROOT / "research/evidence/anchor-return.json"),
            har=digest(har),
            fields=FIELDS,
            cells=cells,
        ),
        "report",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("report", type=Path)
    opts = p.parse_args()
    verify(opts.har, json.loads(opts.report.read_bytes()))
    print("Verified disjoint groups, frozen inputs, native actions, trigger clocks and personal floors.")
