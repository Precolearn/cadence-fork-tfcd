"""Blind predictions and paired accuracy by minimum forced-mate horizon."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import chess
import numpy as np

from . import ladder14, meter, strategy13, strategy14

ARMS = ("v13", "matched", "v14")
SETS = ("ladder", "ladder2")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def predict(folder):
    """Reads only the positions and frozen calibration. Never touches answers."""
    inputs = folder / "positions.json"
    positions = read(inputs)
    memory = read(strategy14.HERE / "retained14.json")
    old = strategy13.Player(21, memory)
    new = strategy14.Player(21, memory)
    rows = {k: [] for k in ARMS}
    for example in positions:
        board = chess.Board(example["fen"])
        for name in ARMS:
            player = old if name == "v13" else new
            limit = rows["v13"][-1]["leaves"] if name == "matched" else None
            start = meter.sample()
            t = time.process_time()
            m = (
                player.choose(board)
                if name != "matched"
                else player.choose(board, budget=max(1, limit))
            )
            cpu = time.process_time() - t
            end = meter.sample()
            record = player.last
            if m not in board.legal_moves or board.fen() != example["fen"]:
                raise ValueError("invalid choice or mutated input")
            if limit is not None and record["leaves"] > limit:
                raise ValueError("unmatched budget")
            rows[name].append(
                dict(
                    **example,
                    uci=m.uci(),
                    cpu_s=cpu,
                    leaves=record["leaves"],
                    nodes=record.get("nodes"),
                    depth=record["depth"],
                    search=record,
                    meter=dict(start=start, stop=end),
                    joules=meter.interval(start, end),
                )
            )
    return dict(inputs=digest(inputs), frozen=freeze(), answers=rows)


def freeze():
    return {
        name: digest(strategy14.HERE / name)
        for name in (
            "chess12.py",
            "strategy13.py",
            "strategy14.py",
            "influence14.json",
            "retained14.json",
        )
    }


def score(folder):
    predictions = read(folder / "predictions.json")
    truth = read(folder / "truth.json")
    if (
        predictions["inputs"] != digest(folder / "positions.json")
        or predictions["frozen"] != freeze()
    ):
        raise ValueError("input or model changed")
    if read(folder / "positions.json") != [dict(id=t["id"], fen=t["fen"]) for t in truth]:
        raise ValueError("answer set changed")
    responses = predictions["answers"]
    submissions = (folder / "agent.txt").read_text().splitlines()
    responses["agent"] = [
        dict(id=int(i), uci=m) for i, m in (line.split() for line in submissions if line.strip())
    ]
    result = {}
    for name, answers in responses.items():
        stats = ladder14.grade(truth, answers)
        if name != "agent":
            runs = [
                (a["meter"]["start"], a["meter"]["stop"], int(c["correct"]))
                for a, c in zip(answers, stats["cases"], strict=True)
            ]
            stats["cost"] = dict(
                cpu_s=sum(a["cpu_s"] for a in answers),
                leaves=sum(a["leaves"] for a in answers),
                nodes=None if name == "v13" else sum(a["nodes"] for a in answers),
                **meter.pool(runs),
            )
        result[name] = stats
    return result


def assess(series):
    rng = np.random.default_rng(1421)
    headroom = np.zeros(20000)
    pass_sets = []
    for scores in series:
        new, agent = scores["v14"], scores["agent"]
        diff = {d: [] for d in (5, 7)}
        for n, a in zip(new["cases"], agent["cases"], strict=True):
            if n["fen"] != a["fen"] or n["id"] != a["id"]:
                raise ValueError("unpaired choices")
            if n["depth"] in diff:
                diff[n["depth"]].append(int(n["correct"]) - int(a["correct"]))
        for sample in diff.values():
            if len(sample) != 20:
                raise ValueError("expected 20 answers at each depth")
            headroom += rng.choice(sample, size=(20000, 20)).mean(axis=1)
        pass_sets.append(
            new["correct"] >= max(64, agent["correct"])
            and all(v["correct"] >= 14 and v["total"] == 20 for v in new["by_depth"].values())
        )
    if len(series) != 2:
        raise ValueError("requires two independent sets")
    lower = float(np.quantile(headroom / 4, 0.05))
    return dict(
        passed=all(pass_sets) and lower >= 0,
        sets=pass_sets,
        deep_lower=lower,
        seed=1421,
        draws=20000,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--predict", action="store_true")
    mode.add_argument("--score", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    seen = set()
    for name in SETS:
        f = args.dir / name
        for x in read(f / "positions.json"):
            k = ladder14.canonical(*ladder14.triple_for(chess.Board(x["fen"])))
            if k in seen:
                p.error("duplicate position")
            seen.add(k)
        if args.predict:
            write(f / "predictions.json", predict(f))
        if args.verify:
            before = read(f / "predictions.json")
            after = predict(f)
            for key in ARMS:
                for x, y in zip(before["answers"][key], after["answers"][key], strict=True):
                    if any(
                        x[k] != y[k]
                        for k in ("uci", "search", "fen", "leaves", "nodes", "depth", "id")
                    ):
                        raise ValueError("prediction mismatch")
    if not args.predict:
        series = [score(args.dir / name) for name in SETS]
        result = dict(gate=assess(series), scores=dict(zip(SETS, series, strict=True)))
        if args.verify:
            if json.loads(json.dumps(result)) != read(args.dir / "depth.json"):
                raise ValueError("scores mismatch")
        else:
            write(args.dir / "depth.json", result)
        print(result["gate"])


if __name__ == "__main__":
    main()
