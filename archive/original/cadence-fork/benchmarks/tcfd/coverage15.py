"""Secondary sensitivity analysis over all voluntary agent moves in regular play."""

import argparse
import os
from functools import cache
from pathlib import Path

import chess

from . import arena12, arena15, transfer14, transfer15
from .depth14 import read, write
from .review14 import _digest


def _extra(folder, info, n, turn, board, players):
    path = folder / f"game{n}-r{turn}.json"
    prefix = tuple(m.uci() for m in board.move_stack)
    key = _digest([info, n, turn, prefix])
    if path.exists():
        data = read(path)
        if data["key"] != key or data.pop("checksum") != _digest(data):
            raise ValueError("supplementary input or cache changed")
        transfer15._check(data["choices"], board)
        return data["choices"], prefix, True
    order = list(transfer15.LIMITS)
    offset = (n + turn) % len(order)
    choices = {
        k: transfer15._decision(players()[k], board, transfer15.LIMITS[k])
        for k in order[offset:] + order[:offset]
    }
    transfer15._check(choices, board)
    data = dict(key=key, choices=choices)
    write(path, dict(**data, checksum=_digest(data)))
    return choices, prefix, False


def collect(root):
    arena = root / "arena"
    model = arena / "model"
    cache_dir = root / "coverage.predictions"
    info = transfer15._identity(model)
    players = cache(lambda: transfer15._players(model))
    rows, forced = [], []
    with arena12.exclusive(cache_dir):
        for n in arena15.IDS:
            game, end = arena15.load(arena / f"game{n}")
            b = chess.Board()
            turn = 0
            for step, m in zip(game["moves"], end.move_stack, strict=True):
                if step["actor"] == "agent":
                    turn += 1
                    if b.legal_moves.count() == 1:
                        forced.append((n, turn))
                    else:
                        origin = (
                            root / "transfer.predictions"
                            if turn in transfer15.ROUNDS
                            else cache_dir
                        )
                        file = origin / f"game{n}-r{turn}.json"
                        if origin != cache_dir and not file.is_file():
                            raise ValueError("freeze the primary sample first")
                        predict = transfer15._load_or_predict if origin != cache_dir else _extra
                        choices, prefix, _ = predict(origin, info, n, turn, b, players)
                        choices["agent"] = dict(uci=m.uci(), seconds=step["seconds"])
                        rows.append(
                            dict(
                                game=n,
                                round=turn,
                                prefix=prefix,
                                ply=b.ply() + 1,
                                fen=b.fen(),
                                choices=choices,
                            )
                        )
                b.push(m)
    if info != transfer15._identity(model):
        raise ValueError("frozen player changed")
    return dict(identity=info, rows=rows, forced=forced)


def evaluate(root):
    if (
        read(root / "arena/status.json")["state"] != "over"
        or not read(root / "review.json")["complete"]
    ):
        raise ValueError("requires final tournament and referee")
    payload = collect(root)
    rows = payload["rows"]
    evaluations, protocol = transfer14._score(
        root / "arena", rows, os.getenv("STOCKFISH_EXECUTABLE")
    )
    dropped = []
    for idx in range(5):
        sub = [r for r in rows if (r["game"] - 1) // 4 != idx]
        if sub:
            dropped.append(
                sum(
                    int(r["choices"]["15"]["success"]) - int(r["choices"]["14"]["success"])
                    for r in sub
                )
                / len(sub)
            )
    return dict(
        **payload,
        protocol=protocol,
        evaluations=evaluations,
        paired=transfer15._paired(rows),
        summary=transfer15._summary(rows),
        omit_opening=dropped,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--predict", action="store_true")
    args = parser.parse_args()
    if args.predict:
        print(len(collect(args.dir)["rows"]))
    else:
        result = evaluate(args.dir)
        write(args.dir / "coverage.json", result)
        print(result["paired"])


if __name__ == "__main__":
    main()
