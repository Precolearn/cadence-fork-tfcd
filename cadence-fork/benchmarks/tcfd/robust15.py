"""Separate seven-ply sensitivity study on additional disjoint root positions."""

import argparse
import random
from pathlib import Path

import chess
import numpy as np

from . import depth15, ladder14, learn15
from .depth14 import digest, read, write


def generate(root):
    excluded = {learn15.key(chess.Board(r["fen"])) for r in read(root / "prior-positions.json")}
    excluded.update(
        learn15.key(chess.Board(fen)) for _, seq in read(root / "paths.json") for fen, _ in seq
    )
    pool = ladder14.pools(*ladder14.solve())[7]
    choices = [p for p in pool if learn15.key(ladder14.board_for(p[0])) not in excluded]
    rng = random.Random(1557)
    rows = []
    for i, (triple, m) in enumerate(rng.sample(choices, 160)):
        t = rng.choice(ladder14.D4)
        b = ladder14.board_for(tuple(t[s] for s in triple), attacker=i % 2 == 0)
        answer = chess.Move(t[m.from_square], t[m.to_square])
        rows.append(dict(id=i + 1, fen=b.fen(), depth=7, uci=answer.uci()))
    return rows


def analyze(folder):
    data = read(folder / "predictions.json")
    truth = read(folder / "truth.json")
    if data["frozen"] != depth15.freeze(folder.parent) or data["inputs"] != digest(
        folder / "positions.json"
    ):
        raise ValueError("changed inputs")
    if truth != generate(folder.parent):
        raise ValueError("pool mismatch")
    scores = {}
    for arm in depth15.ARMS:
        records = data["answers"][arm]
        stats = ladder14.grade(truth, records)
        stats["cost"] = {k: sum(r[k] for r in records) for k in ("leaves", "nodes", "cpu_s")}
        scores[arm] = stats
    diff = [
        int(a["correct"]) - int(b["correct"])
        for a, b in zip(scores["v15"]["cases"], scores["v14"]["cases"], strict=True)
    ]
    samples = np.random.default_rng(1521).choice(diff, size=(20000, len(diff))).mean(axis=1)
    low = float(np.quantile(samples, 0.05))
    return dict(
        scores=scores,
        delta=float(np.mean(diff)),
        lower95=low,
        gains=diff.count(1),
        losses=diff.count(-1),
        noninferior=low > -0.05,
        n=len(diff),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    args = parser.parse_args()
    folder = args.dir / "robust"
    ladder14.write_set(folder, generate(args.dir))
    write(folder / "predictions.json", depth15.predict(folder))
    result = analyze(folder)
    write(folder / "scores.json", result)
    print({name: x["correct"] for name, x in result["scores"].items()}, result["lower95"])


if __name__ == "__main__":
    main()
