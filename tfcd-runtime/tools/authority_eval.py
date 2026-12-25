"""Retrospective partial identification and prospective scoring on a sealed decision ledger."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_authority import PLAN, possibilities
from check_drift import ROOT

from tfcd.artifacts import digest, write
from tfcd.trace import ensure

SOURCE = "67d6e93f09957c38ce46096f0e19f681fb78384d22ecfa3a49797bbca5f78433"
CONDITIONS = ((0, 0, 1), (0, 1, 1), (4, 0, 1), (4, 1, 1), (4, 0, 4))
MAIN = (0, 1, 1)
SIZE = 8


def windows(x, lag):
    """Sum s in [t-8,t-lag). Neither the current nor any future entry can contribute."""
    ticks = np.arange(x.shape[1])
    sums = np.pad(np.cumsum(x, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
    return sums[:, np.maximum(ticks - lag, 0)] - sums[:, np.maximum(ticks - SIZE, 0)]


def winner(first, second, reports, warm, spec):
    lag, b, period = spec
    different = first != second
    queried = (np.arange(first.shape[1]) + warm) % period == 0
    heard = different & queried
    advantage = windows(heard * np.where(first == reports, 1, -1), lag)
    unknown = windows(different, 0) - windows(heard, lag)
    return np.where(advantage > unknown + 2 * b, 1, np.where(-advantage > unknown + 2 * b, -1, 0)).astype(
        np.int8
    )


def table():
    values = np.zeros((9, 9, 9, 2), np.int8)
    for a, h, u, b in np.ndindex(values.shape):
        n = a + h + u
        if n <= SIZE:
            wins = possibilities(a, h, u, b)
            values[a, h, u, b] = int(2 * min(wins) > n) - int(2 * max(wins) < n)
    return values


def compare(first, second, z, y, w, spec, lookup):
    lag, b, period = spec
    picked = winner(first, second, z, w, spec)
    n = first.shape[1]
    diff = first != second
    # Independent check by direct offsets including the unsettled prefix.
    a, h, u, errors, margin = np.zeros((5, *first.shape), dtype=np.int16)
    for age in range(1, SIZE + 1):
        active = diff[:, :-age]
        present = active & (age > lag) & ((np.arange(w, w + n - age) % period) == 0)
        seen = first[:, :-age] == z[:, :-age]
        good = first[:, :-age] == y[:, :-age]
        a[:, age:] += present & seen
        h[:, age:] += present & ~seen
        u[:, age:] += active & ~present
        errors[:, age:] += present & (seen != good)
        margin[:, age:] += active * np.where(good, 1, -1)
    ensure(np.array_equal(lookup[a, h, u, b], picked), "window reconstruction")
    certain = picked != 0
    beyond = errors > b
    unsound = certain & (np.sign(margin) != picked)
    ensure(not np.any(unsound & ~beyond), "impossible past verdict")
    next_trial = certain & diff
    change = (picked == 1) & diff
    selected = np.where(picked == 1, first, second)
    before = second == y
    after = selected == y
    gain = int(after.sum() - before.sum())
    wins = int((change & after).sum())
    ensure(gain == 2 * wins - int(change.sum()), "binary gain")
    metrics = dict(
        steps=diff.size,
        disputes=int(diff.sum()),
        first=int((picked == 1).sum()),
        second=int((picked == -1).sum()),
        unknown=int((~certain).sum()),
        over=int(beyond.sum()),
        false_past=int(unsound.sum()),
        compared=int(next_trial.sum()),
        next_correct=int((next_trial & after).sum()),
        switches=int(change.sum()),
        switch_wins=wins,
        fallback_correct=int(before.sum()),
        chosen_correct=int(after.sum()),
        net=gain,
    )
    return picked, metrics


def ledgers(source):
    current = 1
    groups = {}
    previous = None
    counts = Counter()
    with gzip.open(source, "rt", encoding="ascii") as f:
        for line in f:
            r = json.loads(line)
            counts[r["arm"]] += 1
            if r["arm"] == "single":
                continue
            if current != r["data"]:
                yield current, groups
                groups = {}
                current = r["data"]
            warm = r["warm"]
            ensure(not any(r["forced"][warm:]), "unavailable candidate")
            vectors = np.array(
                [r[k][warm:] for k in ("candidate", "local", "history", "reported", "truth")],
                dtype=np.int8,
            )
            ensure(np.isin(vectors, (0, 1)).all(), "invalid binary trace")
            key = r["world"]
            if key == "fixed":
                previous = vectors[:4]
            if key == "masked":
                ensure(np.array_equal(previous, vectors[:4]), "visible histories differed")
            groups.setdefault(key, []).append(vectors)
    ensure(counts == {"single": 336, "survey": 14400}, "stream count")
    yield current, groups


def evaluate(source):
    plan = ROOT / "research/AUTHORITY_PROTOCOL.md"
    origin = ROOT / "research/evidence/projection.json"
    ensure(digest(plan) == PLAN and digest(origin) == SOURCE, "frozen inputs")
    trace = digest(source)
    ensure(trace == json.loads(origin.read_bytes())["trace"], "unverified ledger")
    combined = {}
    detail = {}
    lookup = table()
    fingerprint = hashlib.sha256()
    for data, groups in ledgers(source):
        ensure(len(groups) == 12, "worlds")
        warm = 24 if data <= 2 else 16
        expected = (12, 12, 9, 21, 21)[data - 1] * 16
        fixed = {}
        for world, rows in groups.items():
            ensure(len(rows) == expected, "group size")
            c, h, p, z, y = np.stack(rows, axis=1)
            for name, first, second in (("shared", c, h), ("expired", 1 - p, p)):
                for spec in CONDITIONS:
                    key = name + "/" + "/".join(map(str, spec))
                    choice, stats = compare(first, second, z, y, warm, spec, lookup)
                    fingerprint.update(choice.tobytes())
                    if world == "fixed":
                        fixed[key] = choice
                    if world == "masked":
                        ensure(np.array_equal(choice, fixed[key]), "selection leaked truth")
                    combined.setdefault(key, {}).setdefault(world, Counter()).update(stats)
                    if spec == MAIN:
                        detail.setdefault(str(data), {}).setdefault(name, {})[world] = stats
        print("Replayed", data, expected * len(groups), flush=True)
    ensure(len(detail) == 5 and len(combined) == 10, "missing comparisons")
    ensure(
        all(sum(v["steps"] for v in parts.values()) == 1257984 for parts in combined.values()), "exposure"
    )
    return dict(
        schema="tfcd.authority.replay.v1",
        protocol=PLAN,
        projection=SOURCE,
        ledger=trace,
        selections=fingerprint.hexdigest(),
        streams=14400,
        combined=combined,
        groups=detail,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("events", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    outcome = evaluate(args.events)
    if args.output:
        ensure(not args.output.exists(), "already exists")
        write(args.output, outcome)
    else:
        ensure(
            outcome == json.loads((ROOT / "research/evidence/authority.json").read_bytes()),
            "replay changed",
        )
    print("Verified historical comparisons", outcome["streams"], outcome["selections"])
