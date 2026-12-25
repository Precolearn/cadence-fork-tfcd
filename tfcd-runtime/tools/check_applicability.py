"""Independently recount the saved decisions. No imports from the evaluation or model code."""

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tfcd.artifacts import digest
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "local",
    "native_on",
    "native_off",
    "knn24",
    "knn48",
    "single",
    "forget",
    "polarity",
    "multi",
    "quadratic",
}
CASES = {"fixed", "reverse", "alternate", "partial", "revisit", "noisy", "masked", "random"}


def recount(row, totals):
    group, world, index = row["group"], row["world"], row["index"]
    stream = f"{group}/{world}/{index}"
    n, warm = (144, 24) if group == "person" else (680, 60)
    changes = (
        [] if world in ("fixed", "random") else [32, 60, 88, 116] if n == 144 else [160, 300, 420, 560]
    )
    if world == "revisit":
        changes = [n // 4, n // 2, 3 * n // 4]
    ensure(row["warm"] == warm and row["changes"] == changes, "phase boundaries")
    truth, reported = row["truth"], row["reported"]
    ctx = row["contexts"]
    ensure(
        set(row["actions"]) == METHODS and set(ctx) == {"native_on", "native_off", "multi", "polarity"},
        "methods",
    )
    ensure(
        all(len(v) == n + 1 and v[0] == 0 and 0 <= min(v) <= max(v) < 8 for v in ctx.values()),
        "context bounds",
    )
    ensure(len(truth) == len(reported) == len(row["events"]) == n, "missing decisions")
    ensure(set(truth) | set(reported) <= {0, 1}, "non-binary feedback")
    for i, event in enumerate(row["events"]):
        action = row["actions"]["native_on"][i]
        ok = action == reported[i]
        ensure(
            (event["stream"], event["tick"]) == (stream, i)
            and event["observed_ns"] == 1 + i * 1_000_000
            and event["stamp_ns"] == event["observed_ns"] + 10
            and event["received_ns"] == event["observed_ns"] + 1_000_000
            and event["model_version"] == max(0, i - 1)
            and event["model_source_ns"] == (1 + (i - 2) * 1_000_000 if i >= 2 else None)
            and event["published_version"] == i + 1
            and event["published_ns"] == event["received_ns"] + 11
            and event["model_published_ns"] == (event["observed_ns"] - 1_000_000 + 11 if i >= 2 else None)
            and event["feedback_source"] == "feedback"
            and event["check"] is None
            and [event["context_before"], event["context_after"]] == ctx["native_on"][i : i + 2]
            and event["outcome"] == ("success" if ok else "failure")
            and (ok or not event["written"])
            and event["replay_steps"] == 0
            and event["local"] == row["actions"]["local"][i]
            and event["issued"] == action == event["local" if event["used_local"] else "proposed"],
            f"bad event {stream} {i}",
        )
        totals.update(sources=1, writes=int(event["written"]), negatives=int(not ok))

    early = {j for start in changes for j in range(start, start + 20)}
    counters = {}
    for key, answers in row["actions"].items():
        ensure(len(answers) == n and set(answers) <= {0, 1}, "invalid decision vector")
        hits = {i for i in range(warm, n) if answers[i] == truth[i]}
        stats = Counter(correct=len(hits), early=len(hits & early), rest=len(hits - early))
        stats.update(
            return_hits=len(hits.intersection(range(changes[-1], changes[-1] + 20)))
            if world == "revisit"
            else 0
        )
        for start, end in itertools.pairwise([*changes, n]):
            counts = np.cumsum([0, *(int(i in hits) for i in range(start, end))])
            recovered = np.flatnonzero(counts[10:] - counts[:-10] >= 8)
            if len(recovered):
                stats.update(recovered=1, recovery_steps=int(recovered[0]) + 10)
        if key in ctx:
            seen = {0}
            for i in range(n):
                new = ctx[key][i + 1]
                if new != ctx[key][i]:
                    stats.update(switches=1, reused=int(new in seen))
                    seen.add(new)
        counters[key] = stats
    return counters


def check_gates(doc):
    comparisons = doc["comparisons"]
    expected = [
        ("fixed", "knn48"),
        ("reverse", "knn48"),
        ("alternate", "knn48"),
        ("alternate", "forget"),
        ("alternate", "polarity"),
    ]
    ensure([(g["world"], g["other"]) for g in comparisons] == expected, "missing comparison")
    ps = []
    for g in comparisons:

        def wins(group, gate=g):
            data = doc["groups"][group][gate["world"]]["methods"]
            return np.subtract(data["multi"]["by_stream"], data[gate["other"]]["by_stream"])

        differences = wins("person")
        draws = np.random.default_rng(241225).integers(12, size=(10000, 12))
        interval = np.quantile(differences[draws].sum(axis=1) / 1440, [0.025, 0.975])
        bound = -0.02 if g["world"] == "fixed" else 0
        ensure(
            g["bound"] == bound and np.allclose(g["ci95"], interval, rtol=0, atol=1e-12),
            "paired interval",
        )
        ensure(abs(g["delta"] - sum(differences) / 1440) < 1e-12, "person delta")
        ensure(abs(g["mixed_delta"] - sum(wins("mixed")) / 12400) < 1e-12, "mixed delta")
        # Integer units of 1/600 remove ambiguity at the -2 percentage point boundary.
        scaled = (differences * 5 + (12 if bound else 0)).tolist()
        count = sum(
            sum(v for v, take in zip(scaled, subset, strict=True) if take) <= 0
            for subset in itertools.product((False, True), repeat=12)
        )
        ps.append(count / 4096)
        ensure(g["p"] == ps[-1], "paired sign test")
    largest = 0
    for rank, index in enumerate(sorted(range(5), key=ps.__getitem__)):
        largest = min(1, max(largest, ps[index] * (5 - rank)))
        gate = comparisons[index]
        result = min(gate["ci95"][0], gate["mixed_delta"]) > gate["bound"] and largest < 0.05
        ensure(gate["p_holm"] == largest and gate["pass"] == result, "gate decision")
    ensure(doc["eligible"] == all(g["pass"] for g in comparisons), "overall decision")


def check(directory):
    doc = json.loads((directory / "comparison.json").read_bytes())
    path = directory / "events.jsonl"
    ensure(doc["trace"] == digest(path), "trace digest mismatch")
    ensure(doc["protocol"] == digest(ROOT / "research/APPLICABILITY_PROTOCOL.md"), "protocol mismatch")
    counts = Counter(replays=0, independent_checks=0)
    tables = defaultdict(dict)
    fixed = {}
    with path.open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            group, world, i = row["group"], row["world"], row["index"]
            table = tables[group, world]
            ensure(i not in table, "duplicate stream")
            table[i] = recount(row, counts)
            if group in ("person", "mixed"):
                if world == "fixed":
                    fixed[group, i] = row["actions"], row["truth"]
                elif world == "masked":
                    ensure((row["actions"], row["reported"]) == fixed[group, i], "masked world leak")
    ensure(dict(counts) == doc["counts"], "wrong source totals")
    cases = {
        "person": CASES,
        "mixed": CASES,
        "founders": {"reversing"},
        "real": {"fixed", "reversing"},
        "margin": {"fixed", "reversing"},
    }
    ensure(set(tables) == {(k, v) for k, worlds in cases.items() for v in worlds}, "missing world")
    ensure({g: set(rows) for g, rows in doc["groups"].items()} == cases, "unexpected reports")
    for (group, world), table in tables.items():
        cell = doc["groups"][group][world]
        people = 12 if group == "person" else 20
        n = 120 if group == "person" else 620
        starts = 0 if world in {"fixed", "random"} else 3 if world == "revisit" else 4
        ensure(set(table) == set(range(people)) and set(cell["methods"]) == METHODS, "incomplete cell")
        ensure(
            (
                cell["streams"],
                cell["scored"],
                cell["early"],
                cell["rest"],
                cell["changes"],
                cell["returns"],
            )
            == (
                people,
                people * n,
                people * starts * 20,
                people * (n - starts * 20),
                people * starts,
                people * 20 if starts == 3 else 0,
            ),
            "denominators",
        )
        for method, result in cell["methods"].items():
            scores = [table[j][method] for j in range(people)]
            ensure(result["by_stream"] == [s["correct"] for s in scores], "unpaired scores")
            measured = Counter({k: v for k, v in result.items() if k != "by_stream"})
            ensure(measured == sum(scores, Counter()), f"wrong total {group} {world} {method}")
    check_gates(doc)
    print(
        f"Verified {sum(map(len, tables.values()))} streams, {counts['sources']} feedback events and 5 gates."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
