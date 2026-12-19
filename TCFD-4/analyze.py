"""Recompute paired differences, recovery curves and latest validated drift snapshot."""

import csv
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import simulate

from benchmarks.tcfd import reversal as model
from benchmarks.tcfd import tracker

ROOT = Path(__file__).resolve().parent


def write(name, item):
    tmp = ROOT / (name + ".tmp")
    tmp.write_text(
        json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    os.replace(tmp, ROOT / name)


def paired(data):
    rng = np.random.default_rng(441)
    seeds = data["seeds"]
    selection = rng.integers(0, len(seeds), (20000, len(seeds)))
    records = {}
    curves = {arm: [] for arm in model.ARMS}
    for row in data["runs"]:
        result = model.summarize([row])
        arm = row["arm"]
        records[row["seed"], arm] = dict(
            accuracy=result["accuracy"],
            first24=result["first24"],
            recovery=result["recovery"]["capped_mean"],
            sustained=result["sustained"]["capped_mean"],
            clean=result["clean"]["retention"],
            windows=result["windows"]["retention"],
            cpu_ms_per_success=result["cpu_ms_per_success"],
            lessons=result["lessons"],
            reviews=result["reviews"],
            successes=result["successes"],
            joules_per_success=result["joules_per_success"],
        )
        curves[arm].extend(model.score(row)["switches"])
    with (ROOT / "seeds.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "arm", *next(iter(records.values()))])
        for key in sorted(records):
            writer.writerow([*key, *records[key].values()])
    comparisons = {}
    for other in ("raw", "lm"):
        results = {}
        for field in (
            "accuracy",
            "first24",
            "recovery",
            "sustained",
            "cpu_ms_per_success",
            "clean",
            "windows",
        ):
            pairs = [(records[s, "selective"][field], records[s, other][field]) for s in seeds]
            if any(a is None or b is None for a, b in pairs):
                results[field] = None
                continue
            delta = np.array([a - b for a, b in pairs])
            samples = delta[selection].mean(axis=1)
            results[field] = dict(
                delta=delta.mean().item(),
                low_high=np.percentile(samples, [2.5, 97.5]).tolist(),
                above=int((delta > 0).sum()),
                below=int((delta < 0).sum()),
            )
        comparisons[other] = results
    return dict(arms=data["summary"], vs=comparisons, times=curves)


def main():
    model.verify(ROOT / "reversal.json")
    simulate.verify(ROOT / "simulation")
    data = paired(model.cd.Receipt.read(ROOT / "reversal.json").body)
    simfile = ROOT / "simulation/simulation.json"
    data["simulation"] = model.cd.Receipt.read(simfile).body["measures"]["pooled"]
    data["by_seed"] = {}
    for seed in model.SEEDS:
        path = simulate.log(ROOT / "simulation", seed)
        with path.open(encoding="utf8") as f:
            _, rows = tracker._read(f)
        data["by_seed"][seed] = streaks(rows)
    data["legacy"] = tracker.status(ROOT / "legacy-seed12.jsonl")
    write("comparison.json", data)
    refresh(data)


def streaks(rows):
    errors = {key: [] for key in rows[0]["choices"]} if rows else {}
    for row in rows:
        if row["origin"] == "owner":
            target = row["token"] - 2
        for key, choice in row["choices"].items():
            errors[key].append(int(choice != target))
    return {
        k: dict(wrong=sum(v), longest=max(sum(g) for _, g in itertools.groupby(v)))
        for k, v in errors.items()
    }


def paced(seed):
    source = ROOT / f"wall-seed{seed}.jsonl"
    snap = ROOT / f"snapshot-{seed}.jsonl"
    if source.exists():
        raw = source.read_bytes()
        if raw.endswith(b"\n"):
            tmp = snap.with_suffix(".tmp")
            tmp.write_bytes(raw)
            os.replace(tmp, snap)
    with snap.open(encoding="utf8") as f:
        status, rows = tracker._read(f)
    with simulate.log(ROOT / "simulation", seed).open(encoding="utf8") as f:
        _, sim = tracker._read(f)
    status["matching_events"] = sum(
        a["choices"] == b["choices"] for a, b in zip(rows, sim[: len(rows)], strict=True)
    )
    status["interim"] = streaks(rows)
    return status


def refresh(data):
    data["paced"] = [paced(18), paced(21)]
    data["asof"] = time.time()
    write("status.json", data["paced"])
    if (ROOT / "template.html").exists():
        html = (ROOT / "template.html").read_text(encoding="utf-8")
        tmp = ROOT / "index.tmp"
        tmp.write_text(
            html.replace("___DATA___", json.dumps(data, allow_nan=False).replace("<", "\\u003c")),
            encoding="utf-8",
        )
        os.replace(tmp, ROOT / "index.html")
    for z in data["paced"]:
        print(
            f"Seed {z['seed']} validated. Matching events {z['matching_events']}/{z['minutes']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
