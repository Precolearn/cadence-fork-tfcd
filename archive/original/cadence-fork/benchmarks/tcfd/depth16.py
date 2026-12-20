"""Two fresh paired KQK sets (generation seeds 1621 and 1632).

Predict from positions only. After both sets of answers have been committed,
score all four arms and compare 16 primarily to full-budget 14. The original
paired resampling protocol and the separate agent gate are retained from 15.
"""

import argparse
import json
import math
import time
from pathlib import Path

import chess

from . import depth14, depth15, ladder14, meter15
from .depth14 import SETS, digest, read, write

SEEDS = (1621, 1632)
ARMS = ("v14", "v15", "v16")
BUDGET = {"v14": 3239, "v15": 1619, "v16": 1619}
ENERGY = ("cpu_joules", "dram_joules", "gpu_joules")


def freeze(root):
    stamps = depth15.freeze(root)
    for name in (
        "strategy16.py",
        "budget16.py",
        "depth16.py",
        "depth15.py",
        "depth14.py",
        "ladder14.py",
        "meter.py",
        "energy.py",
    ):
        stamps[name] = digest(Path(__file__).with_name(name))
    stamps["risk.npz"] = digest(root / "arena/model/risk.npz")
    return stamps


def _players(model):
    from . import strategy14, strategy15, strategy16

    return dict(
        v14=strategy14.Player(),
        v15=strategy15.Player(model=model),
        v16=strategy16.Player(model=model),
    )


def _check_work(name, row):
    for key in ("leaves", "nodes", "depth"):
        value = row[key]
        if type(value) is not int or value < 0 or row["search"][key] != value:
            raise ValueError("invalid search counters")
    if row["leaves"] > BUDGET[name]:
        raise ValueError("evaluation budget exceeded")
    cpu = row["cpu_s"]
    if type(cpu) not in (int, float) or cpu < 0 or not math.isfinite(cpu):
        raise ValueError("invalid CPU time")
    measured = meter15.interval(**row["meter"])
    if measured["elapsed_s"] is None or row["energy"] != measured:
        raise ValueError("invalid energy interval")


def predict(folder):
    """Read neither truth nor submitted agent moves. Keep work for misses too."""
    path = folder / "positions.json"
    stamps = freeze(folder.parent)
    inputs = digest(path)
    players = _players(folder.parent / "arena/model")
    rows = {name: [] for name in ARMS}
    for item in read(path):
        board = chess.Board(item["fen"])
        for name in ARMS:
            player = players[name]
            start = meter15.sample()
            before = time.process_time()
            move = player.choose(board)
            cpu = time.process_time() - before
            stop = meter15.sample()
            if board.fen() != item["fen"] or move not in board.legal_moves:
                raise ValueError("invalid move or mutated input")
            search = player.last
            row = dict(
                **item,
                uci=move.uci(),
                cpu_s=cpu,
                search=search,
                leaves=search["leaves"],
                nodes=search["nodes"],
                depth=search["depth"],
                meter=dict(start=start, stop=stop),
                energy=meter15.interval(start, stop),
            )
            _check_work(name, row)
            rows[name].append(row)
    if inputs != digest(path) or stamps != freeze(folder.parent):
        raise ValueError("input or model changed during prediction")
    return dict(inputs=inputs, frozen=stamps, answers=rows)


def _cost(name, rows):
    for row in rows:
        _check_work(name, row)
    cost = {key: sum(r[key] for r in rows) for key in ("leaves", "nodes", "cpu_s")}
    for key in ENERGY:
        values = [r["energy"][key] for r in rows]
        cost[key] = None if None in values else math.fsum(values)
    return cost


def grade(folder):
    result = read(folder / "predictions.json")
    truth = read(folder / "truth.json")
    path = folder / "positions.json"
    if (
        result["inputs"] != digest(path)
        or result["frozen"] != freeze(folder.parent)
        or read(path) != [dict(id=r["id"], fen=r["fen"]) for r in truth]
    ):
        raise ValueError("changed inputs, model or answer positions")
    answers = result["answers"]
    if set(answers) != set(ARMS):
        raise ValueError("missing control arm")
    lines = (folder / "agent.txt").read_text("utf-8").splitlines()
    answers["agent"] = [
        dict(id=int(i), uci=move) for i, move in (text.split() for text in lines if text.strip())
    ]
    scores = {}
    for name, rows in answers.items():
        stats = ladder14.grade(truth, rows)
        if name != "agent":
            if stats["legal"] != len(rows):
                raise ValueError("illegal player move")
            stats["cost"] = _cost(name, rows)
        scores[name] = stats
    return scores


def paired(series, depths, reference="v14"):
    """Reuse the 15 stratified bootstrap, always subtracting the named reference."""
    return depth15.paired(
        [dict(v15=s["v16"], baseline=s[reference]) for s in series], depths, "baseline"
    )


def assess(series):
    gate = depth14.assess([dict(v14=s["v16"], agent=s["agent"]) for s in series])
    gate["paired"] = {
        k: dict(all=paired(series, ladder14.DEPTHS, k), deepest=paired(series, [7], k))
        for k in ("v14", "v15", "agent")
    }
    return gate


def report(root):
    scores = {name: grade(root / name) for name in SETS}
    return dict(gate=assess(list(scores.values())), scores=scores)


def check_sets(root):
    seen = set()
    for name in SETS:
        rows = read(root / name / "positions.json")
        if len(rows) != 80:
            raise ValueError("expected 80 positions in each set")
        for i, row in enumerate(rows, 1):
            if set(row) != {"id", "fen"} or row["id"] != i:
                raise ValueError("expected blind position and sequential ID")
            board = chess.Board(row["fen"])
            if (
                not board.is_valid()
                or board.occupied.bit_count() != 3
                or not board.pieces(chess.QUEEN, board.turn)
            ):
                raise ValueError("invalid KQK position")
            orbit = ladder14.canonical(*ladder14.triple_for(board))
            if orbit in seen:
                raise ValueError("duplicate position")
            seen.add(orbit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("predict", "score", "verify"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    check_sets(args.dir)
    for name in SETS:
        folder = args.dir / name
        path = folder / "predictions.json"
        if args.predict:
            write(path, predict(folder))
        if args.verify:
            previous = read(path)["answers"]
            current = predict(folder)["answers"]
            for arm in ARMS:
                for x, y in zip(previous[arm], current[arm], strict=True):
                    if any(
                        x[k] != y[k]
                        for k in ("uci", "id", "fen", "search", "leaves", "nodes", "depth")
                    ):
                        raise ValueError("prediction mismatch")
    if not args.predict:
        result = report(args.dir)
        path = args.dir / "depth.json"
        if args.verify:
            if json.loads(json.dumps(result)) != read(path):
                raise ValueError("scores mismatch")
        else:
            write(path, result)
        print(result["gate"])


if __name__ == "__main__":
    main()
