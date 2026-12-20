"""Rescore the experiment from stored actions. Run with the checkout on PYTHONPATH."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from benchmarks.tcfd import claim_gate, drift, grounding, long_context, missions, review, suite

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text(encoding="utf-8"))


def check(valid, detail):
    if not valid:
        raise ValueError(detail)


def reversals():
    stats = {}
    for row in read("review"):
        seed, arm = row["seed"], row["arm"]
        check((seed, arm) not in stats, "duplicate participant")
        series = review.duel.stream(seed, False)
        for i, ((phase, batch), ep) in enumerate(zip(series, row["episodes"], strict=True), 1):
            check(phase == ep["phase"], "phase mismatch")
            hits = [int(a) == t[2] for a, t in zip(ep["actions"], batch, strict=True)]
            check(sum(hits) == ep["hits"] and set(ep["actions"]) <= set("01"), "bad choices")
            old = sum(i == a for i, a in enumerate(ep["probe"]["choices"]))
            check(old == ep["old_hits"] == ep["probe"]["hits"], "bad old task")
            w = ep["work"]
            executed = 96 + int(phase != "direct")
            check(w["outcomes"] == w["executions"] == executed == w["proposals"] - 1, "credit")
            if i in (8, 12, 16):
                check(sum(hits[:24]) == ep["first24"], "early recovery")
                windows = [j for j in range(16, 97) if sum(hits[j - 16 : j]) >= 14]
                check(ep["recovery"] == (windows[0] if windows else None), "recovery time")
        stats[seed, arm] = review.stats(row)
    check(set(stats) == set(itertools.product(drift.SEEDS, review.ARMS)), "incomplete panel")
    with (ROOT / "seed-results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "arm", *next(iter(stats.values()))])
        for key in sorted(stats):
            writer.writerow([*key, *stats[key].values()])
    draws = np.array(list(itertools.product(range(6), repeat=6)))
    paired = {}
    for arm in ("adaptive", "always", "lm"):
        paired[arm] = {}
        for metric in ("first24", "accuracy", "final_old", "cpu_s"):
            diffs = np.array([stats[s, arm][metric] - stats[s, "raw"][metric] for s in drift.SEEDS])
            sample = diffs[draws].mean(axis=1)
            paired[arm][metric] = dict(
                delta=diffs.mean().item(),
                positive=int(sum(diffs > 0)),
                n=len(diffs),
                paired_seed_percentiles=np.percentile(sample, [2.5, 97.5]).tolist(),
            )
    (ROOT / "paired.json").write_text(json.dumps(paired, indent=2) + "\n", encoding="utf-8")


def horizons():
    data = read("drift")
    check(data["clock"] == "simulated", "clock mislabeled")
    check([r["seed"] for r in data["trials"]] == list(drift.SEEDS), "seed coverage")
    for trial in data["trials"]:
        records = trial["trace"]
        expected = list(drift.events(trial["seed"]))
        check(expected == [(r["origin"], r["token"]) for r in records], "drift inputs")
        check(len(records) == 1440 and trial["clock"] == "simulated", "clock")
        for i, row in enumerate(records, 1):
            check(i == row["minute"], "time sequence")
            for mode, count in row["frames"].items():
                extra = 0 if mode.endswith("recent") else i - sum(t <= i for t in drift.CHANGES)
                check(count == 2 * i + extra, "event cost")
    for mode, pooled in data["pooled"].items():
        for i, minutes in enumerate(drift.HORIZONS):
            records = [x["metrics"][mode][i] for x in data["trials"]]
            totals = {
                k: sum(z[k] for z in records)
                for k in ("violations", "losses", "at_risk", "missed", "directives", "frames")
            }
            check(
                pooled[i]
                == dict(
                    minutes=minutes,
                    **totals,
                    violation_rate=totals["violations"] / (6 * minutes),
                    drift_rate=totals["losses"] / totals["at_risk"],
                ),
                "pooled metric",
            )


def context(corpora):
    for row in read("context"):
        check(row["source_sha256"] == suite.digest(Path(long_context.__file__)), "reader")
        size = row["tokens"]
        if corpora:
            path = corpora / f"{size}.txt"
            check(suite.digest(path) == row["sha256"], "corpus digest")
            with path.open("rb") as f:
                check(sum(len(line.split()) for line in f) == size, "corpus length")
            txt = (corpora / f"{size}.questions.txt").read_text("ascii")
            check(txt == row["questions"], "corpus questions")
        for name in ("window", "retrieval"):
            run = row[name]
            predictions = {
                k: run["tasks"][ref["task"]]["response"] for k, ref in row["probes"].items()
            }
            for k, v in long_context.score(row["probes"], predictions).items():
                check(v == run[k], "retrieval score")


def external():
    data = read("claims")
    prompts = grounding.prompts()
    check(prompts == read("prompts"), "prompts")
    candidates = {"rule": claim_gate.answer(prompts, {p: p == (3, 1) for p in claim_gate.PAIRS})}
    for t in data["trials"]:
        gate = dict(zip(claim_gate.PAIRS, t["gate"], strict=True))
        candidates[t["name"]] = claim_gate.answer(prompts, gate)
    scored = grounding.run(candidates)
    check(scored["metrics"] == data["report"]["metrics"], "claim scores")
    check(grounding.run()["metrics"] == read("grounding")["metrics"], "control scores")
    for tasks in read("missions")["results"].values():
        for name, record in tasks.items():
            actions = [step["action"] for step in record["trace"]]
            check(missions.evaluate(name, actions) == record, "tool replay")


def paced():
    path = RESULTS / "wall-30.jsonl"
    if not path.exists():
        return
    lines = path.read_text(encoding="utf-8").splitlines()
    status = drift.wall_status(lines)
    check(status["minutes"] == 30, "expected the first 30 minutes")
    trace = [json.loads(line) for line in lines]
    seed = trace[0]["seed"]
    reference = next(t for t in read("drift")["trials"] if t["seed"] == seed)
    matched = {k: 0 for k in status["metrics"]}
    for row, simulated in zip(trace, reference["trace"][:30], strict=True):
        for name in matched:
            matched[name] += int(row["choices"][name] == simulated["choices"][name])
            check(row["frames"][name] == simulated["frames"][name], "wall frames")
    report = dict(
        seed=seed,
        elapsed=trace[-1]["elapsed_s"],
        matched=matched,
        metrics={k: v[0] for k, v in status["metrics"].items()},
    )
    (ROOT / "paced.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Validated paced interval", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpora", type=Path)
    args = parser.parse_args()
    suite.verify(RESULTS)
    reversals()
    horizons()
    context(args.corpora)
    external()
    paced()
    print("Reversal, horizon, retrieval, claim and mission checks passed.")
