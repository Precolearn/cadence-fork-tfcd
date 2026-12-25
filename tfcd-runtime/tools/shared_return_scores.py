"""A frozen, out-of-process comparison of a shared return against the stronger local choice."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
import numpy as np
from capacity_build import compile_variant
from fault_eval import demand
from local_geometry_scores import bits
from local_witness_scores import ROOT, choices, cohorts, recent, run_local

from tfcd.artifacts import digest, fixture, write

PLAN = "ea6315be793c1a24937d6ddef7f5b181f9cbdd07e1e13ef56452f76b374f6618"
PRIOR = "bd1df5e9282295433e2f320b54904641a96cc4b53bd4f1e4a3d7224855be529c"
SCOPE = {
    "har": (134, 16),
    "phone21": (150, 8),
    "watch21": (158, 8),
    "phone30": (166, 8),
    "watch30": (174, 8),
}
METHODS = ("B", "H", "L", "C", "native", "knn", "witness", "no_start", "no_dip", "no_local", "revive")
KINDS = ("fixed", "fault", "change", "r8", "r20", "r36", "burst", "masked")
LENGTHS = {"r8": 8, "r20": 20, "r36": 36}


def branches(base, k):
    demand(base.shape == (120,) and np.isin(base, [0, 1]).all() and 40 <= k <= 60, "stream")
    truth = np.tile(base, (8, 1)).astype("u1")
    truth[2, k:] ^= 1
    truth[7, k:] ^= 1
    for j, d in enumerate((8, 20, 36), 3):
        truth[j, k : k + d] ^= 1
    shown = truth.copy()
    shown[1, k] ^= 1
    shown[6, k : k + 8] ^= 1
    shown[7, k:] ^= 1
    return truth, shown


def decide(h, c, old, actual, knn, seen):
    entries, _ = choices(h, c, old, actual, knn, seen)
    local = entries[8]
    times = np.arange(len(h))
    warm = times >= 24
    supported = warm & (np.count_nonzero(c[:24] == seen[:24]) >= 18)
    current = recent(c == seen)
    poor = (current <= 2) & warm
    # At t, only count notices previously visible at steps max(24,t-24)..t-1.
    cumulative = np.r_[0, np.cumsum(poor, dtype=int)]
    dip = cumulative[times] > cumulative[np.maximum(times - 24, 0)]
    recovered = (current >= 6) & warm
    weak = (recent(h == seen) <= 4) & (recent(old == seen) <= 4)
    borrow = dip & recovered & weak & supported
    base = [local, h, old, c, actual, knn, entries[-1]]
    for accept in (
        dip & recovered & weak,
        supported & recovered & weak,
        supported & dip & recovered,
        borrow,
    ):
        base.append(np.where(accept, c, local))
    return np.array(base, dtype="u1"), np.array(
        (supported, poor & supported, dip & supported, recovered & supported, borrow), dtype="u1"
    )


def require_twins(routes, flags, k):
    # Truth can change an observable branch only through an earlier receipt.
    for x in (routes, flags):
        for a, b, n in (
            (0, 7, 120),
            (3, 6, 120),
            (0, 1, k + 1),
            (1, 2, k + 2),
            (2, 3, k + 9),
            (2, 4, k + 21),
            (2, 5, k + 37),
        ):
            demand(np.array_equal(x[a, :, :n], x[b, :, :n]), "visible prefix")


def recovery_pair(actions, targets, k):
    a = actions[0, :, k : k + 42] == targets[0, k : k + 42]
    b = actions[7, :, k : k + 42] == targets[7, k : k + 42]
    demand(np.array_equal(a, ~b), "hidden outcomes")
    rows = []
    stamp = np.stack((a, b)).astype(int)
    tally = stamp.cumsum(2)
    windows = tally[:, :, 19:] - np.concatenate(
        (np.zeros_like(tally[:, :, :1]), tally[:, :, :22]), axis=2
    )
    passed = (windows >= 19).any(2)
    for j in range(len(a)):
        rows.append(
            [
                int(a[j].sum()),
                int(b[j].sum()),
                int(a[j, -20:].sum()),
                int(b[j, -20:].sum()),
                int(passed[0, j]),
                int(passed[1, j]),
                int(passed[:, j].all()),
            ]
        )
    return rows


def measure(pred, flags, labels, persons, span, size):
    correct = pred[:, span] == labels[span]
    delta = correct[-1].astype(int) - correct[0].astype(int)
    credits = delta.cumsum()
    accounts = np.bincount(persons[span], weights=delta, minlength=size).astype(int)
    choices = pred[-1, span] != pred[0, span]
    demand(np.array_equal(choices, delta != 0), "payoff support")
    return np.r_[
        correct.shape[1],
        correct.sum(1),
        np.count_nonzero(delta > 0),
        np.count_nonzero(delta < 0),
        int(credits[-1] > 0),
        int(credits[-1] == 0),
        int(credits[-1] < 0),
        int(credits.min() < 0),
        flags[-1, span].sum(dtype=int),
        choices.any(),
        min(0, int(credits.min())),
        credits[-1],
        accounts,
    ].astype(int)


def summarize(rows):
    data = np.stack(rows)
    total = data.sum(0).tolist()
    gain = total[11] - total[1]
    demand(
        gain == total[12] - total[13] == sum(total[22:]) == total[21] and sum(total[14:17]) == len(data),
        "identity",
    )
    return dict(
        steps=total[0],
        scores=dict(zip(METHODS, total[1:12], strict=True)),
        gain=gain,
        wins=total[12],
        losses=total[13],
        paths=total[14:17],
        prefix_harm=total[17],
        ready=total[18],
        used=total[19],
        min_prefix=int(data[:, 20].min()),
        min_path=int(data[:, 21].min()),
        people=total[22:],
    )


def first_alarm(flags, k):
    times = np.flatnonzero(flags[1])
    n = int(times[0]) if len(times) else 120
    if not flags[0, -1]:
        return 0
    if n == 120:
        return 1
    if n <= k:
        return 2
    return 3 if n <= k + 8 else 4


def study(tag, data, lib, models):
    x, y, p, w = data
    ids, idx = np.unique(p, return_inverse=True)
    size = len(ids)
    groups, count = SCOPE[tag]
    samples = count * len(models)
    wire, records, times = (hashlib.sha256() for _ in range(3))
    profile = []
    buckets = {m: {"full": [], "first": []} for m in KINDS}
    for m in LENGTHS:
        buckets[m]["return"] = []
    notices = np.zeros((8, 5), int)
    for g in range(groups, groups + count):
        for i, model in enumerate(models):
            k = int(np.random.default_rng([25123339, g, i]).integers(40, 61))
            values, target, order = hard.draw_balanced(
                x, y, np.random.default_rng([g * 20000 + 200 + i, 56])
            )
            q = values[:120]
            who = idx[order[:120]]
            fixed, seen = branches(target[:120], k)
            c = (q @ w[:4] + w[4] > 0.5).astype("u1")
            records.update(
                bytes([g, i, k])
                + q.astype("<f8").tobytes()
                + who.astype("u1").tobytes()
                + fixed.tobytes()
                + seen.tobytes()
            )
            votes = []
            signals = []
            for j, m in enumerate(KINDS):
                h, a = run_local(lib, model, q, seen[j], wire)
                options = bits(q, seen[j], q[:0], np.zeros(120, int))[0]
                demand(np.array_equal(h, options[0]), "fallback")
                acts, flags = decide(h, c, options[8], a, options[-1], seen[j])
                votes.append(acts)
                signals.append(flags)
                notices[j, first_alarm(flags, k)] += 1
                for part, rows in buckets[m].items():
                    start = {"full": 24, "first": k, "return": k + LENGTHS.get(m, 0)}[part]
                    stop = 120 if part == "full" else start + 20
                    rows.append(measure(acts, flags, fixed[j], who, slice(start, stop), size))
            actions, states = np.array(votes), np.array(signals)
            require_twins(actions, states, k)
            first = np.arange(120)
            burst = (first >= k) & (first < k + 8)
            demand(np.array_equal(fixed[6, burst], 1 - fixed[3, burst]), "eight receipts")
            times.update(actions.tobytes() + states.tobytes())
            profile.append(recovery_pair(actions, fixed, k))
    cases = {m: {part: summarize(rows) for part, rows in parts.items()} for m, parts in buckets.items()}
    demand(cases["change"]["first"] == cases["r20"]["first"] == cases["r36"]["first"], "equal outcomes")
    twins = np.sum(profile, axis=0).tolist()
    demand(
        all(r[0] + r[1] == samples * 42 and r[2] + r[3] == samples * 20 for r in twins), "observability"
    )
    return dict(
        paths=samples,
        people=size,
        groups=[groups, groups + count - 1],
        inputs=records.hexdigest(),
        native=wire.hexdigest(),
        decisions=times.hexdigest(),
        alerts=dict(zip(KINDS, notices.tolist(), strict=True)),
        cases=cases,
        twins=dict(zip(METHODS, twins, strict=True)),
    )


def score(har, wisdm):
    folder = ROOT / "research"
    demand(
        digest(folder / "SHARED_RETURN_PROTOCOL.md") == PLAN
        and digest(folder / "evidence/local-witness.json") == PRIOR,
        "protocol",
    )
    demand(
        digest(har) == "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
        and digest(wisdm) == "6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469",
        "archives",
    )
    panels = {}
    models = fixture()[0]
    with TemporaryDirectory() as build:
        lib = compile_variant(Path(build), "native")
        for name, data in cohorts(har, wisdm):
            record = study(name, data, lib, models)
            panels[name] = record
            print(name, [record["cases"][k]["full"]["gain"] for k in KINDS], flush=True)
    demand(panels.keys() == SCOPE.keys(), "cohorts")
    full = [rec["cases"][kind]["full"] for rec in panels.values() for kind in KINDS[:6]]
    checks = dict(
        stable=sum(item["gain"] >= 0 for item in full),
        improves=sum(
            rec["cases"][kind]["return"]["gain"] > 0 for kind in LENGTHS for rec in panels.values()
        ),
        personal=sum(min(item["people"]) >= 0 for item in full),
        paths=sum(item["min_path"] >= 0 for item in full),
        prefixes=sum(item["min_prefix"] >= 0 for item in full),
    )
    return dict(
        schema="tfcd.shared-return.v1", protocol=PLAN, previous=PRIOR, panels=panels, checks=checks
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("har", "wisdm", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    demand(not args.output.exists(), "destination")
    write(args.output, score(args.har, args.wisdm))
