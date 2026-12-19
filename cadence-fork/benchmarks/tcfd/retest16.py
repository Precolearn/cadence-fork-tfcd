"""Post-hoc delayed retest with no feedback. Count repeated errors explicitly."""

import argparse
import random
from contextlib import ExitStack
from pathlib import Path

from . import arena16, compare13, judge12, review14, transfer14, transfer16
from .depth14 import read, write


def select(rows):
    rng = random.Random(1642)
    picked, seen = [], set()
    for game in arena16.IDS:
        options = [r for r in rows if r["game"] == game]
        rng.shuffle(options)
        count = 0
        for r in options:
            key = tuple(r["fen"].split()[:4])
            if key not in seen:
                seen.add(key)
                picked.append(r)
                count += 1
                if count == 2:
                    break
        if count != 2:
            raise ValueError("insufficient distinct positions")
    rng.shuffle(picked)
    return picked


def show(rows):
    return "\n".join(
        f"{i} {r['fen']} | {' '.join(r['prefix'][-4:])}" for i, r in enumerate(rows, 1)
    )


def submit(root, rows, batch):
    moves = {}
    for item in batch.split():
        idx, uci = item.split("=")
        i = int(idx)
        if not 1 <= i <= len(rows) or i in moves:
            raise ValueError("invalid or duplicate position")
        board = transfer14._board(rows[i - 1])
        if uci not in {a.uci() for a in board.legal_moves}:
            raise ValueError(f"illegal response {i}")
        moves[i] = uci
    if len(moves) != len(rows):
        raise ValueError("incomplete response")
    write(
        root / "recall.json",
        dict(prompt=show(rows), moves=[moves[i + 1] for i in range(len(rows))]),
    )


def summary(pairs):
    def count(result):
        return [sum(result), len(result)]

    return dict(
        memory=count([b["success"] and (a["uci"] == b["uci"]) == a["success"] for a, b in pairs]),
        retained=count([b["success"] and a["uci"] == b["uci"] for a, b in pairs if a["success"]]),
        repaired=count([b["success"] for a, b in pairs if not a["success"]]),
        repeated=count([a["uci"] == b["uci"] for a, b in pairs if a["major"]]),
        success=count([b["success"] for a, b in pairs]),
    )


def score(root):
    base = read(root / "transfer.json")
    rows = select(base["rows"])
    answers = read(root / "recall.json")
    if answers["prompt"] != show(rows):
        raise ValueError("mismatched retest prompt")
    model = root / "arena/model"
    if base["identity"] != transfer16._identity(model):
        raise ValueError("changed models")
    players = transfer16._players(model, "retest")
    records = []
    for row, uci in zip(rows, answers["moves"], strict=True):
        b = transfer14._board(row)
        if b.fen() != row["fen"]:
            raise ValueError("changed position")
        case = {k: row[k] for k in ("game", "round", "ply", "fen")}
        choices = {k: dict(uci=p.choose(b).uci()) for k, p in players.items()}
        choices["agent"] = dict(uci=uci)
        for k, action in choices.items():
            if action["uci"] == row["choices"][k]["uci"]:
                action.update({t: row["choices"][k][t] for t in ("success", "major", "loss_cp")})
        records.append(dict(**case, prefix=tuple(row["prefix"]), choices=choices))
    todo = [(r, k) for r in records for k, v in r["choices"].items() if "success" not in v]
    if todo:
        with ExitStack() as stack:
            engine = judge12.find_engine(None)
            if compare13._sha(Path(engine)) != base["protocol"]["engine_sha256"]:
                raise ValueError("different engine")
            referee = review14._engine(stack, engine)
            for r, k in todo:
                board = transfer14._board(r)
                choice = r["choices"][k]
                result = judge12._row(
                    referee,
                    board,
                    board.parse_uci(choice["uci"]),
                    base["protocol"]["nodes_per_search"],
                )
                loss = result["loss_cp"]
                choice.update(
                    loss_cp=loss,
                    success=loss <= judge12.GOOD,
                    major=loss >= judge12.BLUNDER,
                    review=result,
                )
    scores = {
        k: summary([(a["choices"][k], b["choices"][k]) for a, b in zip(rows, records, strict=True)])
        for k in transfer16.POLICIES
    }
    write(root / "retest.json", dict(seed=1642, summary=scores, rows=records))
    print(scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, required=True)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--show", action="store_true")
    action.add_argument("--reply")
    action.add_argument("--score", action="store_true")
    args = p.parse_args()
    root = args.dir
    if args.score:
        score(root)
        return
    cases = select(read(root / "neutral.json")["rows"])
    if args.show:
        print(show(cases))
    else:
        submit(root, cases, args.reply)


if __name__ == "__main__":
    main()
