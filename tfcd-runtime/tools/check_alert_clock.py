"""Use sets, event-time pairs and polynomial products to verify the alarm controls."""

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

from check_context_lock import ROOT, check
from check_shared_alert import ledger, window
from check_shared_alert_replay import PRIOR

from tfcd.artifacts import digest

RECORD = ROOT / "research/evidence/shared-alert.json"
WIDTH = 680
PERIODS = [[-20, -1], [0, 4], [5, 11], [12, 19], [20, 41], [42, 61]]


def material(folder):
    old = json.loads(PRIOR.read_bytes())["late"]["m7"]
    meta = json.loads(RECORD.read_bytes())["tape"]
    source = folder / "decisions.gz"
    check(
        meta["keys"][0] == "m7"
        and meta["archive"] == digest(source)
        and meta == json.loads((folder / "receipt.json").read_bytes()),
        "source",
    )
    rows = []
    signals = {k: [] for k in ("reported", "accepted", "all_labels")}
    domain = set(range(WIDTH))
    with gzip.open(source, "rb") as f:
        for idx in range(82):
            rec = f.read(1278)
            check(len(rec) == 1278, "record")
            votes, truth, got, used = ledger(rec, idx, old[min(idx, 80)])
            wrong = {j for j, v in enumerate(votes) if v[0] != truth[j]}
            row = [domain, wrong]
            for k in (1, 2):
                different = {j for j, v in enumerate(votes) if v[k] != v[0]}
                row.extend([different & wrong, different - wrong])
            rows.append(row)
            for train, mask in zip(signals.values(), (got, used, domain), strict=True):
                train.append({j for j in domain if len(list(window(wrong & mask, j))) >= 2})
    return rows, signals


def counts(row, mask):
    return [len(s & mask) for s in row]


def mismatch(rows, alerts):
    all_scores = []
    for a in range(4):
        for b in range(20):
            cells = []
            for j, train in enumerate(alerts[:80]):
                p, i = divmod(j, 20)
                target = ((p + a) % 4) * 20 + (i + b) % 20
                cells.append(counts(rows[target], train))
            all_scores.append(list(map(sum, zip(*cells, strict=True))))
    gain = [t[2] - t[3] for t in all_scores[:20]]
    return dict(scores=all_scores, personal=all(s < gain[0] for s in gain[1:]))


def support(rows, alerts, which, scores):
    # Post-hoc sensitivity check. Do all 20 donors agree at each target event?
    votes = [Counter(t for train in alerts[p : p + 20] for t in train) for p in range(0, 80, 20)]
    at = [votes[i // 20][t] for i, row in enumerate(rows[:80]) for t in row[which]]
    check(sum(at) == sum(q[which] for q in scores[:20]), "donor marginal")
    return [len(at), at.count(0), at.count(20), sum(0 < x < 20 for x in at)]


def fraction(x, y):
    d = math.gcd(x, y)
    check(y > 0, "denominator")
    return [x // d, y // d]


def product(groups):
    # The product's total mass bounds every coefficient (even for dense scores).
    bits = math.prod(sum(group.values()) for group in groups).bit_length()
    origin = 0
    value = 1
    for hist in groups:
        start = min(hist)
        origin += start
        value *= sum(n << (bits * (x - start)) for x, n in hist.items())
    result = {}
    while value:
        n = value % (1 << bits)
        if n:
            result[origin] = n
        value >>= bits
        origin += 1
    return result


def law(population, cut):
    n = sum(population.values())
    return dict(
        counts=[list(v) for v in sorted(population.items())],
        total=n,
        mean=fraction(sum(x * m for x, m in population.items()), n),
        tail=fraction(sum(v for x, v in population.items() if x >= cut), n),
    )


def clocks(rows, alerts):
    groups = [[0] * WIDTH for _ in range(20)]
    numerator = 0
    for j, (row, active) in enumerate(zip(rows, alerts, strict=True)):
        target = groups[17 if j == 80 else j % 20]
        for sign, events in [(1, row[2]), (-1, row[3])]:
            for t in active:
                for u in events:
                    target[(u - t) % WIDTH] += sign
            numerator += sign * len(active) * len(events)
    shared = list(map(sum, zip(*groups, strict=True)))
    joint = law(product([Counter(u) for u in groups]), shared[0])
    common = law(Counter(shared), shared[0])
    check(
        joint["total"] == 680**20 and joint["mean"] == common["mean"] == fraction(numerator, 680), "mass"
    )
    peak = sum(len(row[2]) for row in rows)
    lower = fraction(numerator, 680 * peak) if peak and not any(r[3] for r in rows) else None
    return dict(observed=shared[0], grouped=joint, common=common, lower=lower)


def times(rows, alerts, cuts):
    windows = [[0] * 8 for _ in range(7)]
    onset = [[0] * 2 for _ in range(25)]
    first = [[] for _ in cuts]
    for row, active in zip(rows, alerts, strict=True):
        for j, c in enumerate(cuts):
            options = active.intersection(range(c, c + 62))
            if not options:
                first[j].append([0, 0, 0])
            else:
                start = min(options)
                period = range(start, min(start + 13, c + 62))
                first[j].append([start - c + 1, len(row[1].intersection(period)), len(period)])
        grouped = [set() for _ in windows]
        for t in range(WIDTH):
            k = next((j for j, (a, b) in enumerate(PERIODS) if any(a <= t - c <= b for c in cuts)), 6)
            grouped[k].add(t)
        for totals, points in zip(windows, grouped, strict=True):
            record = [len(points), len(points & row[1]), *counts(row, points & active)]
            for j, n in enumerate(record):
                totals[j] += n
        for t in active:
            if t - 1 not in active:
                for j in range(max(t - 12, 0), min(t + 13, WIDTH)):
                    onset[j + 12 - t][0] += 1
                    onset[j + 12 - t][1] += int(j in row[1])
    return dict(windows=windows, first=first, onset=onset)


def verify(folder, report):
    rows, signals = material(folder)
    panels = {}
    for key, alerts in signals.items():
        paired = mismatch(rows, alerts)
        shifted = [160, 296, 416, 560]
        panels[key] = dict(
            pairing=paired,
            eighty=clocks(rows[:80], alerts[:80]),
            all_normal=clocks(rows[:81], alerts[:81]),
            baseline=times(rows[:80], alerts[:80], [160, 300, 420, 560]),
            shifted=times(rows[80:81], alerts[80:81], shifted),
            missing=times(rows[81:], alerts[81:], shifted),
        )
        print(
            key,
            "[total, none firing, all firing, mixed] on errors, L rescues, H losses:",
            [support(rows, alerts, j, paired["scores"]) for j in [1, 2, 5]],
        )
    check(
        json.loads(report.read_bytes())
        == dict(
            schema="tfcd.alert-clock.v1",
            protocol=digest(ROOT / "research/ALERT_CLOCK_PROTOCOL.md"),
            parent=digest(RECORD),
            fields=["alerts", "errors", "saved_L", "lost_L", "saved_H", "lost_H"],
            bins=PERIODS,
            panels=panels,
        ),
        "complete clock comparison",
    )
    print("Verified 240 person-phase shifts and six 20-person products.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    opt = p.parse_args()
    verify(opt.folder, opt.report)
