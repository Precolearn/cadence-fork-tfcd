"""Score frozen paths. Only completed judgments that can affect a deadline enter the risk bounds."""

import gzip
import hashlib
from collections import Counter
from fractions import Fraction

import numpy as np
from fault_eval import demand
from learning_eval import SWITCHES

from tfcd.artifacts import fixture

RATES = ("0", "0.0000098506", "0.0001", "0.000298", "0.001", "0.00200788048", "0.01")
SCALE = 10**12
WIDTH = 3 * (680 // 8)


def records(blob):
    demand(blob and len(blob) % WIDTH == 0, "partial record")
    return np.unpackbits(np.frombuffer(blob, dtype="u1"), bitorder="little").reshape(-1, 3, 680)


def read_family(source, h):
    first = source.read(WIDTH)
    demand(len(first) == WIDTH, "missing clean path")
    count = int(records(first)[0, 1].sum())
    rest = source.read(WIDTH * count)
    demand(len(rest) == WIDTH * count, "missing branch")
    h.update(first)
    h.update(rest)
    return records(first + rest)


def recoveries(correct):
    cols = []
    for start, stop in zip(SWITCHES, (*SWITCHES[1:], 680), strict=True):
        hits = correct[:, start:stop].cumsum(axis=1, dtype=np.int16)
        totals = hits[:, 19:].copy()
        totals[:, 1:] -= hits[:, :-20]
        ok = totals >= 19
        cols.append(np.where(ok.any(axis=1), np.argmax(ok, axis=1) + 20, 0))
    return np.stack(cols, axis=1)


def exposure(queries, failures, lag):
    end = SWITCHES[-1] + 41 - lag
    sites = np.flatnonzero(queries[0])
    demand(len(sites) == len(failures) - 1 == len(queries) - 1, "enumeration")
    n = int(np.count_nonzero(sites < end))
    counts = queries[: n + 1, :end].sum(axis=1)
    demand(int(counts[0]) == n and np.all(counts[1:] > 0), "eligibility")
    return (
        n,
        bool(failures[0]),
        Counter((int(q), bool(bad)) for q, bad in zip(counts[1:], failures[1 : n + 1], strict=True)),
    )


def person_risk(path, p):
    q0, clean_bad, faults = path
    demand(0 <= p <= 1 and sum(faults.values()) == q0, "risk input")
    other = 1 - p
    known = [Fraction(0), Fraction(0)]
    known[clean_bad] = other**q0
    for (q, bad), n in faults.items():
        demand(q >= 1, "empty error branch")
        known[bad] += n * p * other ** (q - 1)
    demand(sum(known) <= 1, "overlapping paths")
    return known[1], 1 - known[0]


def risk(paths):
    result = {}
    for rate in RATES:
        high = low = Fraction(1)
        for path in paths:
            a, b = person_risk(path, Fraction(rate))
            low *= 1 - b
            high *= 1 - a
        result[rate] = [int((1 - high) * SCALE), SCALE - int(low * SCALE)]
    return result


def case_metrics(batch, truth, hold, lag, person):
    actions, checks, final = batch.transpose(1, 0, 2)
    sites = np.flatnonzero(checks[0])
    demand(len(sites) + 1 == len(batch), "one path per check")
    before = np.arange(680)[None, :] <= sites[:, None] + lag
    demand(not np.any((batch[1:, :2] != batch[0, :2]) & before[:, None, :]), "changed before reply")
    right = actions == truth
    times = recoveries(right)
    ok = (times > 0) & (times <= 42)
    missed = ~ok.all(axis=1)
    lost = ok[0] & ~ok[1:]
    gained = ~ok[0] & ok[1:]
    rows, cols = np.nonzero(lost)
    delta = sites[rows] + lag + 1 - np.asarray(SWITCHES)[cols]
    demand(np.all(delta <= 41), "loss after deadline")
    where = np.bincount(np.searchsorted([0, 10, 20], delta, side="right"), minlength=4)
    scores = (final == hold).sum(axis=1)
    end = SWITCHES[-1] + 41 - lag
    demand(not np.any(ok[1:][sites >= end] != ok[0]), "late report changed deadline")
    m = Counter(
        founders=1,
        clean_ok=int(ok[0].sum()),
        clean_score=int(right[0, 60:].sum()),
        clean_checks=len(sites),
        clean_hold=int(scores[0]),
        fault_ok=int(ok[1:].sum()),
        fault_no_recovery=int(np.count_nonzero(times[1:] == 0)),
        fault_checks=int(checks[1:].sum()),
        bad_sites=int(lost.any(axis=1).sum()),
        safe_cuts=int((ok[0] & ~lost.any(axis=0)).sum()),
        vulnerable=int(lost.any(axis=0).sum()),
        gained=int(gained.sum()),
        lost=len(rows),
        false_success=int((~right[0, sites[rows]]).sum()),
        false_failure=int(right[0, sites[rows]].sum()),
        before=int(where[0]),
        early=int(where[1]),
        middle=int(where[2]),
        late=int(where[3]),
        drop_all=int(scores[0] - scores.min()),
    )
    witness = None
    if len(rows):
        k, c = int(rows[0]), int(cols[0])
        witness = dict(
            founder=200 + person,
            flip=int(sites[k]),
            cut=SWITCHES[c],
            correct=bool(right[0, sites[k]]),
            clean=times[0].tolist(),
            after=times[k + 1].tolist(),
            clean_checks=len(sites),
            after_checks=int(checks[k + 1].sum()),
        )
    return (
        m,
        witness,
        sites[rows].tolist(),
        int(times[0].max()),
        int(times[1:].max()),
        exposure(checks, missed, lag),
    )


def score(file, cases):
    _, raw, y = fixture()
    base = np.argmax(raw[:, :, :2], axis=2)
    h = hashlib.sha256()
    groups = {}
    paths = 0
    with gzip.open(file, "rb") as source:
        for mode, name, reps in cases:
            runs = []
            for rep in range(reps):
                combined = Counter()
                people = []
                sites = []
                first = None
                one = clean = slow = 0
                for i in range(20):
                    batch = read_family(source, h)
                    paths += len(batch)
                    part, w, flips, c, s, tree = case_metrics(
                        batch, y[i], base[(i + 10) % 20], 0 if mode == "instant" else 4, i
                    )
                    combined.update(part)
                    people.append(tree)
                    sites.extend(flips)
                    one = max(one, part["drop_all"])
                    first = first or w
                    clean = max(clean, c)
                    slow = max(slow, s)
                runs.append(
                    dict(
                        rep=rep,
                        totals=combined,
                        drop_one=one,
                        clean_slowest=clean,
                        fault_slowest=slow,
                        example=first,
                        earliest=min(sites, default=None),
                        latest=max(sites, default=None),
                        risk=risk(people),
                    )
                )
            totals = Counter()
            for row in runs:
                totals.update(row["totals"])
            groups[mode + "/" + name] = dict(
                schedules=runs, totals=totals, robust=totals["safe_cuts"] == 80 * reps
            )
        demand(not source.read(1), "extra paths")
    return dict(groups=groups, trace=h.hexdigest(), paths=paths, steps=680 * paths, scale=SCALE)
