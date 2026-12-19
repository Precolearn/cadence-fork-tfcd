"""Post-hoc sensitivity to referee effort on the original sample, without changing the gate."""

import argparse
import os
from contextlib import ExitStack
from pathlib import Path

from . import compare13, evidence16, judge12, review14, transfer14, transfer16
from .depth14 import digest, read, write


def check(root):
    path = root / "transfer.json"
    data = read(path)
    executable = judge12.find_engine(os.getenv("STOCKFISH_EXECUTABLE"))
    if data["protocol"]["engine_sha256"] != compare13._sha(Path(executable)):
        raise ValueError("different referee")
    nodes = 10 * data["protocol"]["nodes_per_search"]
    rows = [r for r in data["rows"] if r["round"] in transfer16.ROUNDS]
    scores = {}
    with ExitStack() as stack:
        referee = review14._engine(stack, executable)
        for row in rows:
            board = transfer14._board(row)
            if board.fen() != row["fen"]:
                raise ValueError("different position")
            for action in row["choices"].values():
                idx = action["evaluation"]
                if idx not in scores:
                    scores[idx] = judge12._row(
                        referee, board, board.parse_uci(action["uci"]), nodes
                    )
                new = scores[idx]
                if new["fen"] != row["fen"] or new["uci"] != action["uci"]:
                    raise ValueError("wrong evaluation reference")
                loss = new["loss_cp"]
                action.update(
                    previous=action["success"],
                    success=loss <= judge12.GOOD,
                    major=loss >= judge12.BLUNDER,
                )
    result = dict(
        source=digest(path),
        nodes=nodes,
        sample=len(rows),
        candidates=len(scores),
        counts={k: sum(r["choices"][k]["success"] for r in rows) for k in transfer16.POLICIES},
        changed={
            k: sum(r["choices"][k]["success"] != r["choices"][k]["previous"] for r in rows)
            for k in transfer16.POLICIES
        },
        checks=[evidence16.bootstrap(rows, s) for s in (1521, 1621)],
    )
    print(result)
    return dict(**result, scores=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path)
    root = parser.parse_args().dir
    write(root / "sensitivity.json", check(root))


if __name__ == "__main__":
    main()
