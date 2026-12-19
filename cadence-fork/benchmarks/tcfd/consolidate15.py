"""Stage a native update from TCFD 15 wins without changing tournament state.

No engine inference, retrospective cost substitution or test-answer training.
Odd opening groups provide demonstrations, even groups check transfer.
"""

import argparse
import random
import time
from pathlib import Path

import chess
import numpy as np

from cadence import Brain

from . import arena15, ladder14, learn15, meter15, strategy15
from .depth14 import digest, read, write


def guard(root):
    excluded = {
        learn15.key(chess.Board(r["fen"]))
        for f in [root / "prior-positions.json", root / "robust/positions.json"]
        for r in read(f)
    }
    excluded.update(
        learn15.key(chess.Board(fen)) for _, seq in read(root / "paths.json") for fen, _ in seq
    )
    pool = ladder14.pools(*ladder14.solve())
    rng = random.Random(1597)
    rows = []
    for depth in (5, 7):
        group = [x for x in pool[depth] if learn15.key(ladder14.board_for(x[0])) not in excluded]
        for i, (triple, move) in enumerate(rng.sample(group, 20)):
            b = ladder14.board_for(triple, attacker=i % 2 == 0)
            rows.append(dict(id=len(rows) + 1, fen=b.fen(), depth=depth, uci=move.uci()))
    ladder14.write_set(root / "guard", rows)


def demonstrations(arena):
    if read(arena / "status.json")["state"] != "over":
        raise ValueError("wait for the final result")
    train, check = [], []
    for n in arena15.IDS:
        data, end = arena15.load(arena / f"game{n}")
        if data["tcfd_version"] != 15 or data["state"] != "over":
            continue
        result = "1-0" if data["tcfd_color"] == "white" else "0-1"
        if data["result"] != result:
            continue
        b = chess.Board()
        path = []
        for s, m in zip(data["moves"], end.move_stack, strict=True):
            if s["actor"] == "tcfd" and b.legal_moves.count() > 1 and s["search"].get("reads"):
                path.append((n, b.fen(), m.uci()))
            b.push(m)
        group = (n - 1) // 4 + 1
        (train if group % 2 else check).extend(path[-8:])
    return train, check


def ranks(brain, rows):
    """Reciprocal rank of a played action in the unsearched native readout."""
    reciprocal = []
    for _, fen, uci in rows:
        b = chess.Board(fen)
        moves = list(b.legal_moves)
        x = []
        for m in moves:
            b.push(m)
            x.append(strategy15.transition(b, m))
            b.pop()
        values = strategy15.read(brain, x)
        v = values[moves.index(chess.Move.from_uci(uci))]
        rank = 1 + np.sum(values > v) + (np.sum(values == v) - 1) / 2
        reciprocal.append(1 / float(rank))
    return float(np.mean(reciprocal)) if reciprocal else None


def test_guard(player, rows):
    answers = []
    for row in rows:
        move = player.choose(chess.Board(row["fen"]))
        answers.append(dict(id=row["id"], uci=move.uci(), leaves=player.last["leaves"]))
    return answers


def decide(before, after, transfer):
    lost = sum(a["correct"] and not b["correct"] for a, b in zip(before, after, strict=True))
    work = [sum(a["leaves"] for a in rows) for rows in [before, after]]
    accepted = (
        bool(before)
        and lost == 0
        and work[1] <= work[0] * 1.05
        and None not in transfer
        and transfer[1] > transfer[0]
    )
    return dict(
        lost=lost, work=work, accepted=accepted, selected="candidate" if accepted else "arena/model"
    )


def stage(root):
    base = root / "arena/model"
    destination = root / "candidate"
    source = digest(base / "path.npz")
    train, check = demonstrations(root / "arena")
    if not train or not check:
        return dict(accepted=False, selected="arena/model", reason="insufficient wins")
    before = Brain.load(base / "path.npz")
    protected = read(root / "guard/positions.json")
    blocked = {learn15.key(chess.Board(fen)) for _, fen, _ in check}
    blocked.update(learn15.key(chess.Board(r["fen"])) for r in protected)
    paths = [("won", [(fen, move) for _, fen, move in train])]
    x, y, kept = learn15.examples(paths, blocked, 1597)
    if not len(x):
        return dict(accepted=False, selected="arena/model", reason="no eligible updates")
    old_mrr = ranks(before, check)
    start = meter15.sample()
    cpu = time.process_time()
    learning = before.lesson(x, y)
    seconds = time.process_time() - cpu
    stop = meter15.sample()
    destination.mkdir(exist_ok=False)
    candidate = before.save(destination / "path.npz")
    new_mrr = ranks(Brain.load(candidate), check)
    outcomes = [
        test_guard(strategy15.Player(directory), protected) for directory in [base, destination]
    ]
    # Read the separate answer file only after both sets of choices exist.
    truth = read(root / "guard/truth.json")
    if protected != [dict(id=r["id"], fen=r["fen"]) for r in truth]:
        raise ValueError("unpaired guard")
    for group in outcomes:
        for record, item in zip(group, truth, strict=True):
            record["correct"] = record["uci"] == item["uci"]
    gate = decide(*outcomes, [old_mrr, new_mrr])
    if source != digest(base / "path.npz"):
        raise ValueError("frozen reader changed")
    return dict(
        **gate,
        original=source,
        candidate=digest(candidate),
        samples=len(x),
        kept=kept,
        train=train,
        check=check,
        transfer_mrr=[old_mrr, new_mrr],
        guard=outcomes,
        lesson=learning,
        cpu_s=seconds,
        meter=dict(start=start, stop=stop),
        energy=meter15.interval(start, stop),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    if args.prepare:
        guard(args.dir)
    else:
        result = stage(args.dir)
        write(args.dir / "consolidation.json", result)
        print(result["selected"])


if __name__ == "__main__":
    main()
