"""Post-hoc controls. Never modifies the live strategy or any grading data."""

import argparse
from pathlib import Path
from unittest.mock import patch

import chess
import numpy as np

from . import chess12, depth14, ladder14, strategy13, strategy14


def ablate(folder):
    memory = depth14.read(strategy14.HERE / "retained14.json")
    players = {
        "no_memory": strategy14.Player(memory=strategy13.empty()),
        "no_priors": strategy14.Player(memory=strategy13.empty()),
        "no_proof": strategy14.Player(memory=memory),
    }
    summary = {}
    for source in depth14.SETS:
        items = depth14.read(folder / source / "positions.json")
        original = depth14.read(folder / source / "predictions.json")["answers"]["v14"]
        answers = {k: [] for k in players}
        for name, player in players.items():
            for item in items:
                board = chess.Board(item["fen"])
                if name == "no_proof":
                    with patch.object(player, "_force", return_value=None):
                        move = player.choose(board)
                elif name == "no_priors":
                    with patch.object(
                        chess12, "_score", side_effect=lambda _, rows: np.zeros(len(rows))
                    ):
                        move = player.choose(board)
                else:
                    move = player.choose(board)
                answers[name].append(dict(**item, uci=move.uci(), leaves=player.last["leaves"]))
        grades = {}
        for key, rows in answers.items():
            grade = ladder14.grade(depth14.read(folder / source / "truth.json"), rows)
            grade["changed"] = sum(
                a["uci"] != b["uci"] for a, b in zip(original, rows, strict=True)
            )
            grade["leaves"] = sum(r["leaves"] for r in rows)
            grades[key] = grade
        summary[source] = grades
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    depth14.write(args.out, ablate(args.dir))
