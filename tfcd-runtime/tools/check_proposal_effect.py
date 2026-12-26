"""Recompute each offer from prefix sums and independently replay all accepted actions."""

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_anchor_return import shifts
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_issued_history import alternate, replay
from check_live_proposal import comparators, dataset, decode, fit, starts
from check_reference_size import budget
from learning_eval import advance

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession

FIELDS = [
    "score",
    "uses",
    "win",
    "loss",
    "first_lost",
    "up",
    "tie",
    "down",
    "worst",
    "against_k",
    "total_right",
    "split_right",
    "split_wrong",
]


def freeze(library, m, x, y):
    instance = AuditSession(m, guarded=True, library=library)
    receipt = None
    for t in range(25):
        step = advance(instance, x[t], receipt, t, 0)
        receipt = step.action == int(y[t])
    snapshot = instance.checkpoint()
    copy = AuditSession.restore(m, snapshot, library=library)
    guess = np.array([copy.recall(q, step.context) for q in x[24:]])
    check(guess[0] == step.action and snapshot == copy.checkpoint(), "restart recall")
    return guess


def bells(a, y, change):
    enabled, n, when, _ = shifts(a, y[24:], 8)
    windows = np.zeros(680, int)
    if change:
        for j, t in enumerate((160, 300, 420, 560), 1):
            windows[t + 1 : t + 43] = j
    bins = np.bincount(windows[when], minlength=5)
    on = int((bins[1:] > 0).sum())
    return [int(enabled), n, on, len(when) - int(bins[0]) - on, int(bins[0]), list(map(int, when))]


def decide(a, h, y, p, split):
    win = 2 * (a == y[24:]).astype(int) - 1
    enough = int((win[:36] > 0).sum()) >= 24 and 3 <= a[:36].sum() <= 33
    if split:
        win[a == h[24:]] = 0
    accumulated = np.r_[0, win.cumsum()]
    evidence = accumulated[36:-1] - accumulated[12:-25]
    offer = np.where(evidence >= 2, a[36:], h[60:])
    difference, _ = budget(offer, y[60:], p[60:], h[60:], a[36:], enough)
    return h[60:] ^ np.abs(difference)


def details(actions, a, h, y, p, k):
    local = h[60:]
    target = y[60:]
    owners = p[60:]
    indices = np.unique(owners)
    change = actions != local
    correct = actions == target
    right = a[36:] == target
    off = local != a[36:]
    gain = correct.astype(int) - (local == target)
    per = (gain * (owners[None, :] == indices[:, None])).cumsum(1)
    last = per[:, -1]
    lost = starts(actions, local, target, owners)[1]
    score = int(correct.sum())
    values = [
        score,
        change.sum(),
        (gain == 1).sum(),
        (gain == -1).sum(),
        lost,
        (last > 0).sum(),
        (last == 0).sum(),
        (last < 0).sum(),
        max(0, -per.min()),
        score - k,
        right.sum(),
        (off & right).sum(),
        (off & ~right).sum(),
    ]
    encoded = sum(1 << int(n) for n in np.flatnonzero(change)).to_bytes(78, "little").hex()
    return dict(values=list(map(int, values)), changes=encoded)


def check_one(lib, m, x, y, p, record, rev, stamp):
    h, k = comparators(x, y)
    first, _ = replay(lib, m, x, y, h, None, stamp)
    second, _ = replay(lib, m, x, y, h, h[60:], stamp)
    predictions = dict(
        native=first[24:, 0].astype(int),
        home=second[24:, 0].astype(int),
        frozen=freeze(Path(lib._name), m, x, y),
        linear=fit(x, y),
    )
    baseline = [int((v[60:, 4] == y[60:]).sum()) for v in (first, second)] + [k]
    output = {}
    for source in ("live", "frozen", "linear"):
        for rule in ("split", "all"):
            key = source + "_" + rule
            actions = decode(record["arms"][key]["changes"], h)
            issued, _ = replay(lib, m, x, y, h, actions, stamp)
            check(np.array_equal(issued[:60], first[:60]), "common prefix")
            a = issued[24:, 0].astype(int) if source == "live" else predictions[source]
            check(np.array_equal(issued[60:, 4], decide(a, h, y, p, rule == "split")), "proposal effect")
            result = details(actions, a, h, y, p, k)
            for which in ("native", "home"):
                advice = predictions[which] if source == "live" else a
                alt = decide(advice, h, y, p, rule == "split")
                result[which] = [
                    int((alt == y[60:]).sum()),
                    int((alt != h[60:]).sum()),
                    int((alt != actions).sum()),
                    int((advice[36:] != a[36:]).sum()),
                ]
            output[key] = result
    return dict(
        original=baseline,
        signals={name: bells(a, y, rev) for name, a in predictions.items()},
        arms=output,
    )


def returns(group, panels):
    # Post hoc. A return means a fresh opportunity to borrow and an actual changed issue.
    totals = np.zeros((5, 7), int)
    sites = [60, 160, 300, 420, 560, 680]
    for name, case in panels.items():
        if not name.endswith("reversing"):
            continue
        for i, row in enumerate(case["rows"]):
            x, y, _ = dataset(group, None, i, int(name.split("/")[0]), "real", "reversing")
            h, _ = comparators(x, y)
            labels = y[60:]
            a = fit(x, y)
            actual = decode(row["arms"]["linear_all"]["changes"], h)
            changed = actual != h[60:]
            enabled = bool(row["signals"]["linear"][0])
            raw = 2 * (a == y[24:]).astype(int) - 1
            ok = np.lib.stride_tricks.sliding_window_view(raw, 24).sum(-1)[12:-1] >= 2
            offer = enabled & ok
            prior = None
            for j, (begin, end) in enumerate(pairwise(sites)):
                span = slice(begin - 60, end - 60)
                z = changed[span]
                offers = offer[span]
                starts_after_zero = bool(offers.any() and prior is not None and not prior)
                totals[j] += [
                    int(offers.any()),
                    int(z.any()),
                    int(z.sum()),
                    int(((actual[span] == labels[span]) & z).sum()),
                    int(offers.sum()),
                    int(starts_after_zero),
                    int(starts_after_zero and z.any()),
                ]
                prior = offers[-1]
    return totals.tolist()


def check_all(har, report):
    group = read(har)[0]
    models, raw, _ = fixture()
    panels = {}
    with TemporaryDirectory() as tmp:
        lib = alternate(Path(tmp))
        for start in [20200, 2027011201, 2027011301, 2027011401, 2027011501]:
            for world in ("fixed", "reversing"):
                key = f"{start}/real/{world}"
                case = report["cells"][key]
                mark = hashlib.sha256()
                rows = []
                for i, m in enumerate(models):
                    v = dataset(group, raw, i, start, "real", world)
                    got = check_one(lib, m, *v, case["rows"][i], world == "reversing", mark)
                    check(got == case["rows"][i], key + str(i))
                    rows.append(got)
                sums = np.sum([v["original"] for v in rows], axis=0).tolist()
                methods = {}
                for name in rows[0]["arms"]:
                    matrix = np.array([r["arms"][name]["values"] for r in rows])
                    total = matrix.sum(0).tolist()
                    total[8] = int(matrix[:, 8].max())
                    methods[name] = dict(
                        total=total,
                        passed=total[1] > 0
                        and total[8] < 2
                        and min(total[0] - sums[1], total[0] - sums[2]) >= 0,
                    )
                panels[key] = dict(base=sums, rows=rows, trace=mark.hexdigest(), methods=methods)
                check(panels[key] == case, "ledger")
                print(key, flush=True)
    expected = dict(
        schema="tfcd.proposal-effect.v1",
        protocol=digest(ROOT / "research/PROPOSAL_EFFECT_PROTOCOL.md"),
        parent=digest(ROOT / "research/evidence/live-proposal.json"),
        har=digest(har),
        fields=FIELDS,
        proxy=["score", "uses", "altered", "moved"],
        cells=panels,
    )
    check(expected == report, "all")
    print("Linear periods", returns(group, panels))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("report", type=Path)
    p = cli.parse_args()
    check_all(p.har, json.loads(p.report.read_bytes()))
    print("Verified personal overdrafts, closed histories, frozen queries, alarm sites and shadow bias.")
