"""Check the two paired resampling seeds and export the actual denominators."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np

from . import arena16, review16, transfer16
from .depth14 import digest, read, write


def bootstrap(rows, seed):
    # Integer per-game counts keep the margin boundary exact.
    blocks = {}
    for x in rows:
        if x["game"] not in arena16.IDS:
            raise ValueError("expected regular positions only")
        a, b = x["choices"]["16"], x["choices"]["14"]
        row = blocks.setdefault(x["game"], [0, 0])
        row[0] += int(a["success"]) - int(b["success"])
        row[1] += 1
    if len(blocks) < 2:
        raise ValueError("not enough games for paired inference")
    data = np.array([blocks[n] for n in sorted(blocks)])
    indices = np.random.default_rng(seed).integers(len(data), size=(20000, len(data)))
    draws = data[indices].sum(axis=1)
    delta = draws[:, 0] / draws[:, 1]
    lo, bound, hi = np.quantile(delta, [0.025, 0.05, 0.975]).tolist()
    return dict(seed=seed, lower95=bound, interval=[lo, hi], passed=bound > -0.05)


def comparisons(rows, report):
    if report["work"]["eligible"] != len(rows):
        raise ValueError("unpaired data")
    check = [bootstrap(rows, seed) for seed in (1521, 1621)]
    if not math.isclose(check[0]["lower95"], report["paired"]["lower95"]):
        raise ValueError("primary bootstrap differs")
    x = Counter()
    for r in rows:
        a, b = r["choices"]["16"], r["choices"]["14"]
        x["same"] += a["uci"] == b["uci"]
        x["gain"] += a["success"] and not b["success"]
        x["loss"] += b["success"] and not a["success"]
        x["shallower_loss"] += b["success"] and not a["success"] and a["depth"] < b["depth"]
    return dict(
        work=report["work"],
        summary=report["summary"],
        paired=report["paired"],
        paired_check=check,
        passed=all(c["passed"] for c in check),
        decisions=dict(x),
    )


def table(filename, rows):
    with filename.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evidence(root):
    review = read(root / "review.json")
    if not review["complete"] or read(root / "verification.json") != [
        g["result"] for g in review["games"]
    ]:
        raise ValueError("game count or results inconsistent")
    games = [g for g in review["games"] if g["phase"] == "regular"]
    if [g["id"] for g in games] != list(arena16.IDS):
        raise ValueError("missing games")
    for g in games:
        ledger = root / "arena" / f"game{g['id']}" / "match.json"
        g["steps"] = read(ledger)["moves"]
        if digest(ledger) != g["ledger_sha256"]:
            raise ValueError("ledger changed")
    agent = review16._summary(games, "agent")
    entry = {str(v): review["versions"][str(v)]["tcfd"] for v in arena16.VERSIONS}
    entry["agent"] = agent
    steps = {}
    for version in arena16.VERSIONS:
        actual = [
            s
            for g in games
            if g["tcfd_version"] == version
            for s in g["steps"]
            if s["actor"] == "tcfd"
        ]
        cap = arena16.BUDGET[version]
        if any(s["leaves"] > cap or s["leaves"] < 0 for s in actual):
            raise ValueError("budget exceeded")
        rss = [s["meter"][p]["rss_bytes"] for s in actual for p in ("start", "stop")]
        steps[version] = dict(
            n=len(actual),
            cap=cap,
            highest=max(s["leaves"] for s in actual),
            mean=sum(s["leaves"] for s in actual) / len(actual),
            rss=[min(rss), max(rss)] if None not in rss else None,
            risk_reads=sum(s["search"].get("probes", 0) for s in actual),
            static_hits=sum(s["search"].get("static_hits", 0) for s in actual),
        )
    data = read(root / "transfer.json")
    if data["identity"] != transfer16._identity(root / "arena/model"):
        raise ValueError("transfer inputs have changed")
    if data["hashes"] != {str(g["id"]): g["ledger_sha256"] for g in games}:
        raise ValueError("different game records")
    if any(data["protocol"].get(k) != v for k, v in review["protocol"].items()):
        raise ValueError("different judges")
    rows = data["rows"]
    sample = [x for x in rows if x["round"] in transfer16.ROUNDS]
    if agent["judge"]["counterfactual"] != data["summary"]["agent"]["success"] or agent["cost"][
        "decisions"
    ] != len(rows) + len(data["forced"]):
        raise ValueError("agent denominators differ")
    result = dict(
        regular=entry,
        telemetry=steps,
        terminations=Counter(g["termination"] for g in review["games"]),
        sample=comparisons(sample, data["sample"]),
        full=comparisons(rows, data),
    )
    table(
        root / "decisions.csv",
        [
            dict(
                version=g["tcfd_version"],
                phase=g["phase"],
                **{
                    k: r.get(k)
                    for k in (
                        "game",
                        "ply",
                        "round",
                        "side",
                        "actor",
                        "san",
                        "uci",
                        "alternative",
                        "loss_cp",
                        "planning",
                        "counterfactual",
                        "memory",
                        "recovery",
                        "cross_memory",
                        "repeat_major",
                        "depth",
                        "path_reads",
                        "reranked",
                        "uncertainty",
                        "dynamic",
                        "probes",
                        "static_hits",
                        "leaves",
                        "nodes",
                        "cpu_s",
                        "cpu_joules",
                        "dram_joules",
                        "gpu_joules",
                        "fen",
                    )
                },
            )
            for g in review["games"]
            for r in g["rows"]
        ],
    )
    table(
        root / "positions.csv",
        [
            dict(
                game=x["game"],
                ply=x["ply"],
                turn=x["round"],
                sample=x["round"] in transfer16.ROUNDS,
                policy=k,
                fen=x["fen"],
                **{
                    key: y.get(key)
                    for key in (
                        "uci",
                        "loss_cp",
                        "success",
                        "major",
                        "cpu_s",
                        "leaves",
                        "nodes",
                        "depth",
                        "uncertainty",
                        "dynamic",
                    )
                },
            )
            for x in rows
            for k, y in x["choices"].items()
        ],
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, required=True)
    root = p.parse_args().dir
    result = evidence(root)
    write(root / "metrics.json", result)
    print({k: result[k]["paired_check"] for k in ("sample", "full")})


if __name__ == "__main__":
    main()
