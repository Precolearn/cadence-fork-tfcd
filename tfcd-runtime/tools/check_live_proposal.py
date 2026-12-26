"""Audit recorded substitutions with the second interface and reconstruct choices from their own past."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_anchor_return import shifts
from check_cohort_alarm import read
from check_context_lock import ROOT, check, sample
from check_issued_history import alternate, replay
from check_local_sign import CUT, UNIT, neighbors
from check_reference_size import budget, proposal

from tfcd.artifacts import digest, fixture

NAMES = ["direct", "direct_id", "turn", "turn_id", "fixed", "fixed_id"]
COLUMNS = [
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
]


def dataset(group, raw, i, start, which, world):
    if which == "real":
        r = np.random.default_rng([start + i, 55])
        base, labels, p = group
        order = np.concatenate([r.choice(np.where(labels == k)[0], 340, replace=False) for k in (0, 1)])
        r.shuffle(order)
        x, y, who = base[order], labels[order], p[order]
    else:
        x, y = sample(None, raw, i, False, draw=start - 200)[0]
        who = np.zeros(680, int)
    if world == "reversing":
        y[160:300] ^= 1
        y[420:560] ^= 1
    return x, y, who


def comparators(x, y):
    # Wire labels may be unsigned. Zero must vote -1 in 2*y-1.
    y = np.asarray(y, dtype=np.int64)
    ring, sim = neighbors(x)
    weight = np.maximum(0, (sim[:-1] * UNIT).astype(np.int64) - CUT)
    check(np.max(sim) <= 1.001, "grid")
    local = (np.sum(weight * (2 * y[ring[:-1]] - 1), axis=1) > 0).astype(int)
    # Only grade after the 48 slots are full, with the most recent point first on exact ties.
    positions = np.arange(60, 680)[:, None] - np.arange(1, 49)
    delta = x[positions] - x[60:, None, :]
    rank = np.argsort((delta * delta).sum(-1), axis=1, kind="stable")[:, :5]
    selected = positions[np.arange(620)[:, None], rank]
    knn = y[selected].sum(1) >= 3
    return local, int((knn == y[60:]).sum())


def fit(x, y):
    a = np.vstack((np.eye(5)[:4], np.column_stack((x[:24], np.ones(24)))))
    coef = np.linalg.lstsq(a, np.r_[np.zeros(4), y[:24]], rcond=None)[0]
    return (x[24:] @ coef[:4] + coef[4] >= 0.5).astype(int)


def history(mode, table, base, y, h, ids, fixed, k):
    current = table[:, 0].astype(int)
    forecast = fixed if mode.startswith("fixed") else current[24:]
    actual = table[60:, 4].astype(int)
    p = ids if mode.endswith("_id") else np.zeros_like(ids)
    enabled, warm, bells, _ = shifts(forecast, y[24:], 8)
    suggest = proposal(forecast, y[24:], h[24:], p[24:], bells)
    if mode.startswith("direct"):
        suggest = np.where(forecast[36:] == suggest, suggest, h[60:])
    paid, _ = budget(suggest, y[60:], p[60:], h[60:], forecast[36:], enabled)
    check(np.array_equal(actual, h[60:] ^ np.abs(paid)), "unjustified intervention")
    z = ids[60:]
    accounts = np.where(z[None, :] == np.unique(z)[:, None], paid, 0).cumsum(1)
    end = accounts[:, -1]
    correct = int((actual == y[60:]).sum())
    edits = actual != h[60:]
    delta = np.flatnonzero(current[60:] != base[60:, 0])
    possible = current[60:] != h[60:]
    rows = [
        correct,
        warm,
        enabled,
        len(bells),
        edits.sum(),
        (paid == 1).sum(),
        (paid == -1).sum(),
        (end > 0).sum(),
        (end == 0).sum(),
        (end < 0).sum(),
        max(0, -accounts.min()),
        correct - k,
        (possible & (current[60:] == y[60:])).sum(),
        (possible & (current[60:] != y[60:])).sum(),
        len(delta),
        60 + delta[0] if len(delta) else -1,
    ]
    packed = sum(1 << int(j) for j in np.flatnonzero(edits)).to_bytes(78, "little").hex()
    return dict(values=list(map(int, rows)), alarms=list(map(int, bells)), changes=packed)


def decode(text, h):
    mask = int.from_bytes(bytes.fromhex(text), "little")
    check(mask.bit_length() <= 620 and len(text) == 156, "width")
    return h[60:] ^ np.array([mask >> i & 1 for i in range(620)])


def panel(lib, models, examples, claimed):
    sha = hashlib.sha256()
    rows = {v: [] for v in NAMES}
    original = []
    for i, (x, y, p) in enumerate(examples):
        h, k = comparators(x, y)
        n, _ = replay(lib, models[i], x, y, h, None, sha)
        fallback, _ = replay(lib, models[i], x, y, h, h[60:], sha)
        check(np.array_equal(fallback[60:, 4], h[60:]), "fallback")
        original.append([int((q[60:, 4] == y[60:]).sum()) for q in [n, fallback]] + [k])
        fixed = fit(x, y)
        for v in NAMES:
            path = claimed["modes"][v]["rows"][i]
            planned = decode(path["changes"], h)
            table, _ = replay(lib, models[i], x, y, h, planned, sha)
            check(np.array_equal(n[:60], table[:60]), "warm")
            value = history(v, table, n, y, h, p, fixed, k)
            check(path == value, v)
            rows[v].append(value)
    totals = np.sum(original, 0).tolist()
    modes = {}
    for v in NAMES:
        matrix = np.array([r["values"] for r in rows[v]])
        total = int(matrix[:, 0].sum())
        worst = int(matrix[:, 10].max())
        changed = int(matrix[:, 4].sum())
        modes[v] = dict(
            rows=rows[v],
            correct=total,
            depth=worst,
            changed=changed,
            passed=total >= max(totals[1:]) and changed != 0 and worst < 2,
        )
    return dict(
        original=original,
        trace=sha.hexdigest(),
        native=totals[0],
        home=totals[1],
        knn=totals[2],
        modes=modes,
    )


def starts(issues, home, label, owners):
    """Each item is one actual departure from home, in issue order for one owner."""
    wins = first = late = none = stay = 0
    for who in np.unique(owners):
        off = np.flatnonzero((owners == who) & (issues != home))
        if not len(off):
            none += 1
            continue
        outcomes = 2 * (issues[off] == label[off]).astype(int) - 1
        tally = outcomes.cumsum()
        check(not (tally[:-1] < 0).any() and tally[-1] >= -1, "loan after lock")
        wins += int(outcomes[0] > 0)
        if outcomes[0] < 0:
            first += 1
        elif tally[-1] < 0:
            late += 1
        else:
            stay += 1
    return [wins, first, late, none, stay]


def first_losses(group, report):
    counts = {v: np.zeros(5, int) for v in ("direct_id", "turn_id", "fixed_id")}
    for key, entry in report["cells"].items():
        start, kind, world = key.split("/")
        if kind != "real":
            continue
        for i in range(20):
            x, y, ids = dataset(group, None, i, int(start), kind, world)
            home, _ = comparators(x, y)
            for name in counts:
                r = entry["modes"][name]["rows"][i]
                issued = decode(r["changes"], home)
                vals = starts(issued, home[60:], y[60:], ids[60:])
                check(vals[1] + vals[2] == r["values"][9], "last account")
                counts[name] += vals
    return {k: arr.tolist() for k, arr in counts.items()}


def verify(har, report):
    base = read(har)[0]
    m, raw, _ = fixture()
    results = {}
    with TemporaryDirectory() as folder:
        lib = alternate(Path(folder))
        for start in (20200, 2027011201, 2027011301):
            for kind in ("real", "margin"):
                for world in ("fixed", "reversing"):
                    path = f"{start}/{kind}/{world}"
                    items = [dataset(base, raw, i, start, kind, world) for i in range(20)]
                    view = report["cells"][path]
                    checked = panel(lib, m, items, view)
                    check(checked == view, "complete " + path)
                    results[path] = checked
                    print(path, flush=True)
    check(
        report
        == dict(
            schema="tfcd.live-proposal.v1",
            protocol=digest(ROOT / "research/LIVE_PROPOSAL_PROTOCOL.md"),
            hard=digest(ROOT / "research/evidence/hard.json"),
            har=digest(har),
            fields=COLUMNS,
            cells=results,
        ),
        "report",
    )
    print("First win, first loss, later loss, never used, survived", first_losses(base, report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    verify(args.har, json.loads(args.result.read_bytes()))
    print("Verified closed-loop live advice, local fallbacks, personal ledgers and complete histories.")
