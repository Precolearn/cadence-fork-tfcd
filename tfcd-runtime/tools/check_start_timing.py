"""Post-seal verification with exact counts of valid assignments after fixing each possible entry."""

import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_issued_history import alternate, replay
from check_live_proposal import comparators, dataset, fit

from tfcd.artifacts import digest, fixture

TEST = [2027011901, 2027012001, 2027012101]


def multiplicity(lengths, required):
    ways = 1
    later = 0
    for k in sorted(required, reverse=True):
        choices = sum(int(n >= k) for n in lengths) - later
        take = required[k]
        if take == 0:
            continue
        if choices < take:
            return 0
        ways *= comb(choices, take)
        later += take
    return ways


def settle(sequence, index):
    part = np.asarray(sequence[index:], dtype=int)
    totals = part.cumsum()
    lock = np.flatnonzero(totals < 0)
    end = int(lock[0]) + 1 if lock.size else len(part)
    return int(part[0] == -1), int(totals[end - 1]), end


def control(seqs, ranks):
    lengths = list(map(len, seqs))
    denom = multiplicity(lengths, ranks)
    check(denom > 0, "infeasible")
    out = {k: [Fraction(), Fraction()] for k in ("U", "Q", "repeat")}
    uses = [0] * len(lengths)
    for k, n in ranks.items():
        pool = [j for j, size in enumerate(lengths) if size >= k]
        remaining = ranks.copy()
        remaining[k] -= 1
        fixed = 0
        for i in pool:
            nx = multiplicity(lengths[:i] + lengths[i + 1 :], remaining)
            fixed += nx
            uses[i] += nx
            for j, value in enumerate(settle(seqs[i], k - 1)[:2]):
                out["Q"][j] += Fraction(value * nx, denom)
                out["repeat"][j] += Fraction(value * n, len(pool))
        check(fixed == n * denom, "rank count")
    check(all(i <= denom for i in uses), "one allocation")
    for seq in seqs:
        for j, value in enumerate(settle(seq, 0)[:2]):
            out["U"][j] += Fraction(value * sum(ranks.values()), len(lengths))
    return {k: list(map(str, v)) for k, v in out.items()}


def eligible(h, a, y):
    if (a[:36] == y[24:60]).sum() < 24 or not 3 <= a[:36].sum() <= 33:
        return np.zeros(620, bool)
    signed = 2 * (a == y[24:]).astype(int) - 1
    prefix = np.r_[0, signed.cumsum()]
    return (a[36:] != h[60:]) & (prefix[36:-1] - prefix[12:-25] >= 2)


def position(name, seq):
    if name == "A":
        return 0
    if name == "J":
        return 1
    wanted = 1 if name == "W" else -1
    hit = np.flatnonzero(seq == wanted)
    return int(hit[0]) + 1 if len(hit) else len(seq)


def inspect(lib, m, x, y, p, rev, mark):
    h, knn = comparators(x, y)
    a = fit(x, y)
    base, _ = replay(lib, m, x, y, h, None, mark)
    windows = eligible(h, a, y)
    places = [np.flatnonzero(windows & (p[60:] == i)) for i in np.unique(p[60:])]
    available = [v for v in places if len(v)]
    values = 2 * (a[36:] == y[60:]).astype(int) - 1
    seqs = [values[pos] for pos in available]
    mask = np.zeros(680, bool)
    if rev:
        mask[160:300] = True
        mask[420:560] = True
    methods = {}
    ranks = Counter()
    for name in ("A", "J", "W", "B"):
        changes = np.zeros(620, int)
        count = bad = floor = 0
        for pos, seq in zip(available, seqs, strict=True):
            start = position(name, seq)
            if start >= len(pos):
                continue
            if name == "W":
                ranks[start + 1] += 1
            first, _, length = settle(seq, start)
            paid = pos[start : start + length]
            changes[paid] = values[paid]
            floor = max(floor, -int(changes[paid].cumsum().min()))
            count += 1
            bad += first
        actions = h[60:] ^ (changes != 0)
        issued, _ = replay(lib, m, x, y, h, actions, mark)
        check(
            np.array_equal(base[:60], issued[:60]) and np.array_equal(actions, issued[60:, 4]), "issues"
        )
        check(
            np.array_equal(changes, (actions == y[60:]).astype(int) - (h[60:] == y[60:]).astype(int)),
            "paid",
        )
        methods[name] = dict(
            active=count,
            first_loss=bad,
            first_win=count - bad,
            moves=int(np.count_nonzero(changes)),
            net=int(changes.sum()),
            floor=floor,
            during=int(changes[mask[60:]].sum()),
        )
    return dict(
        home=int((h[60:] == y[60:]).sum()),
        knn=knn,
        people=len(places),
        eligible=len(seqs),
        offers=int(windows.sum()),
        methods=methods,
        controls=control(seqs, ranks),
        ranks=[list(item) for item in sorted(ranks.items())],
    )


def totals(rows, digest_):
    summary = {k: sum(r[k] for r in rows) for k in ("people", "home", "knn", "eligible", "offers")}
    arms = {}
    for key in "AJWB":
        parts = [r["methods"][key] for r in rows]
        arms[key] = {f: (max if f == "floor" else sum)(z[f] for z in parts) for f in parts[0]}
    expected = {}
    for k in ("U", "Q", "repeat"):
        expected[k] = [
            str(sum(map(Fraction, col))) for col in zip(*(r["controls"][k] for r in rows), strict=True)
        ]
    x, y = arms["A"], arms["W"]
    improves = (
        y["active"] > 0
        and y["first_loss"] < x["first_loss"]
        and Fraction(y["first_loss"], y["active"]) < Fraction(x["first_loss"], x["active"])
    )
    accepted = (
        improves
        and summary["home"] + y["net"] >= max(summary["home"], summary["knn"])
        and y["floor"] <= 1
    )
    bad, score = map(Fraction, expected["Q"])
    selection = y["first_loss"] < bad and y["net"] > score
    return dict(
        **summary,
        methods=arms,
        controls=expected,
        action=accepted,
        select=selection,
        replace=accepted and selection and y["net"] >= x["net"],
        rows=rows,
        trace=digest_,
    )


def verify(har, result):
    group = read(har)[0]
    models, raw, _ = fixture()
    cells = {}
    with TemporaryDirectory() as folder:
        lib = alternate(Path(folder))
        for seed in [20200, 2027011201, 2027011301, 2027011401, 2027011501, *TEST]:
            for name in ("fixed", "reversing"):
                key = f"{seed}/real/{name}"
                mark = hashlib.sha256()
                rows = []
                for i, m in enumerate(models):
                    z = inspect(
                        lib, m, *dataset(group, raw, i, seed, "real", name), name == "reversing", mark
                    )
                    check(result["cells"][key]["rows"][i] == z, key + str(i))
                    rows.append(z)
                cells[key] = totals(rows, mark.hexdigest())
                check(cells[key] == result["cells"][key], key)
                print(key, flush=True)
    check(
        result
        == dict(
            schema="tfcd.start-timing.v1",
            protocol=digest(ROOT / "research/START_TIMING_PROTOCOL.md"),
            parent=digest(ROOT / "research/evidence/proposal-effect.json"),
            har=digest(har),
            test=TEST,
            units=["first_loss", "net"],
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
    print("Verified rank assignments, stopping positions, actions, receipts and checkpoints.")
