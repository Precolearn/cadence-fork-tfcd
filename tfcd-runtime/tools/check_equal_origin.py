"""Rebuild equal-budget comparisons by augmented least squares and post-seal substitution."""

import argparse
import hashlib
import json
from math import factorial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_anchor_return import shifts
from check_cohort_alarm import packet, read
from check_context_lock import ROOT, check, votes
from check_issued_history import alternate, replay
from check_reference_size import budget, proposal

from tfcd.artifacts import digest, fixture

KEYS = ["L", "D", "R", "P", "G", "W", "M"]
PAIR = ["PL", "PD", "PR", "PG", "PW", "PM", "DL"]
FRESH = [2027011601, 2027011701, 2027011801]


def refit(stream, donor, key, side):
    x, y = stream[:2]
    u, v, p = [a[:24] for a in donor[:3]]
    g = np.random.default_rng([key, side, 111]).permutation(v)
    rng = np.random.default_rng([key, side, 112])
    w, m = np.empty_like(v), np.empty(24, float)
    frozen = 0
    count = 1
    for who in np.unique(p):
        ix = p == who
        b = v[ix]
        w[ix] = rng.permutation(b)
        ones = int(sum(b))
        m[ix] = np.mean(b)
        if len(set(b)) == 1:
            frozen += len(b)
        count *= factorial(len(b)) // factorial(ones) // factorial(len(b) - ones)
    diagnostics = [frozen, count, int((g != v).sum()), int((w != v).sum())]
    fits = {}
    for arm, extra, label in zip(
        KEYS, [x[:0], x[:24], x[24:48], u, u, u, u], [y[:0], y[:24], y[24:48], v, g, w, m], strict=True
    ):
        rows = np.concatenate((x[:24], extra))
        A = np.vstack((np.eye(5)[:4], np.c_[rows, np.ones(len(rows))]))
        b = np.r_[np.zeros(4), y[:24], label]
        beta = np.linalg.lstsq(A, b, rcond=None)[0]
        fits[arm] = (np.c_[x[48:], np.ones(632)] @ beta >= 0.5).astype(int)
    return fits, diagnostics


def metrics(delta, ids, affected, flip, first):
    personal = np.zeros((len(np.unique(ids)), len(ids)), int)
    personal[np.searchsorted(np.unique(ids), ids), np.arange(len(ids))] = delta
    totals = personal.sum(axis=1)
    one = personal[np.arange(len(totals)), (personal != 0).argmax(axis=1)]
    return [
        int(delta.sum()),
        int(delta[affected].sum()),
        int(delta[~affected].sum()),
        int(delta[affected & (np.arange(84, 680) >= first)].sum()),
        int(delta[flip].sum()),
        -min(0, int(personal.cumsum(axis=1).min())),
        int((totals > 0).sum()),
        int((totals == 0).sum()),
        int((totals < 0).sum()),
        int((one > 0).sum()),
        int((one < 0).sum()),
        int((delta != 0).sum()),
    ]


def aggregate(rows):
    fields = [
        "net",
        "change",
        "stable",
        "after",
        "during",
        "floor",
        "win",
        "tie",
        "loss",
        "first_win",
        "first_loss",
        "moves",
    ]
    sums = np.sum(rows, axis=0)
    sums[5] = max(x[5] for x in rows)
    return dict(zip(fields, map(int, sums), strict=True))


def safe(row, required):
    return row["net"] >= required and min(row[k] for k in ("change", "stable", "after", "during")) >= 0


def reconstruct(lib, models, draws, side, w, start):
    mark = hashlib.sha256()
    rows = {k: [] for k in KEYS + PAIR}
    totals = {k: np.zeros(3, int) for k in KEYS}
    groups = {k: {} for k in PAIR}
    home = near = native = 0
    shuffle = []
    for i, (m, (cuts, both)) in enumerate(zip(models, draws, strict=True)):
        samples = both[side]
        x, base, who, order = samples
        n = {"fixed": 0, "all": len(order), "minor": len(order) // 2, "one": 1}[w]
        changed = np.isin(who, order[:n])
        inv = changed & (np.searchsorted(cuts, np.arange(680), side="right") % 2 == 1)
        y = base ^ inv
        forecasts, diag = refit(samples, both[1 - side], start + i, side)
        shuffle.append(diag)
        (neighbor, _), (local, _) = votes(x, y, x[:0], lengths=(48,))
        h, k = (np.array(list(z), dtype=int) for z in (local, neighbor))
        old, _ = replay(lib, m, x, y, h, None, mark)
        home += int((h[84:] == y[84:]).sum())
        near += int((k[84:] == y[84:]).sum())
        native += int((old[84:, 4] == y[84:]).sum())
        gains = {}
        enabled = {}
        section = (who[84:], changed[84:], inv[84:], cuts[0])
        for key, a in forecasts.items():
            ready, _, edges, _ = shifts(a, y[48:], 8)
            offer = proposal(a, y[48:], h[48:], who[48:], edges)
            paid, _ = budget(offer, y[84:], who[84:], h[84:], a[36:], ready)
            plan = np.r_[old[60:84, 4].astype(int), h[84:] ^ np.abs(paid)]
            new, _ = replay(lib, m, x, y, h, plan, mark)
            check(
                np.array_equal(old[:84], new[:84]) and np.array_equal(new[60:, 4], plan), "common history"
            )
            mark.update(a.astype(np.uint8).tobytes())
            mark.update(np.asarray([e + 24 for e in edges] + [-1], dtype="<i2").tobytes())
            rows[key].append(metrics(paid, *section))
            gains[key] = paid
            enabled[key] = int(ready)
            totals[key] += [int(ready), len(edges), int((a[36:] == base[84:]).sum())]
        for key in PAIR:
            a, b = key
            diff = gains[a] - gains[b]
            rows[key].append(metrics(diff, *section))
            label = f"{enabled[a]}{enabled[b]}"
            groups[key].setdefault("n" + label, 0)
            groups[key].setdefault("delta" + label, 0)
            groups[key]["n" + label] += 1
            groups[key]["delta" + label] += int(diff.sum())
    methods = {}
    for key in KEYS:
        entry = aggregate(rows[key])
        check(entry["floor"] <= 1, "account limit")
        entry["armed"], entry["alarms"], entry["raw"] = map(int, totals[key])
        entry["passed"] = safe(entry, max(0, near - home)) and entry["moves"] > 0
        methods[key] = entry
    pairs = {}
    for key in PAIR:
        z = aggregate(rows[key])
        check(z["net"] == methods[key[0]]["net"] - methods[key[1]]["net"], "pairing")
        z.update(groups[key])
        z["better"] = safe(z, 1) and methods[key[0]]["passed"]
        pairs[key] = z
    return dict(
        home=home,
        knn=near,
        native=native,
        methods=methods,
        versus=pairs,
        trace=mark.hexdigest(),
        shuffle=shuffle,
        primary=pairs["PR"]["better"],
        strong=all(pairs[k]["better"] for k in PAIR[:6]),
    )


def verify(har, report):
    pools = read(har)
    models, _, _ = fixture()
    cells = {}
    with TemporaryDirectory() as folder:
        lib = alternate(Path(folder))
        for start in [2027010901, 2027011001, 2027011101, *FRESH]:
            draws = [packet(pools, start + i) for i in range(20)]
            for side, name in enumerate(["train", "test"]):
                for w in ("fixed", "all", "one", "minor"):
                    key = f"{start}/{name}/{w}"
                    row = reconstruct(lib, models, draws, side, w, start)
                    for k, v in row.items():
                        check(v == report["cells"][key][k], key + "/" + k)
                    cells[key] = row
                    print(key, flush=True)
    check(
        report
        == dict(
            schema="tfcd.equal-origin.v1",
            protocol=digest(ROOT / "research/EQUAL_ORIGIN_PROTOCOL.md"),
            parent=digest(ROOT / "research/evidence/issued-history.json"),
            har=digest(har),
            test=FRESH,
            shuffle_fields=["frozen", "orbit", "global_flips", "within_flips"],
            cells=cells,
        ),
        "report",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    verify(args.har, json.loads(args.result.read_bytes()))
    print(
        "Verified 7 matched policies, shuffles, post-seal actions, receipts, checkpoints and individual contrasts."
    )
