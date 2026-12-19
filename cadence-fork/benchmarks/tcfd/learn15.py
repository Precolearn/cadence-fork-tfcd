"""Offline trajectory consolidation. Teacher receives no answers or engine feedback."""

import argparse
import random
import time
from pathlib import Path

import chess
import numpy as np

from cadence import Brain

from . import ladder14, strategy14, strategy15
from .depth14 import digest, read, write


def trace(b, depth, proofs):
    """Extract every attacking decision from an AND/OR certificate."""
    move = proofs[b._transposition_key(), depth]
    if not move or move not in b.legal_moves:
        raise ValueError("invalid certificate")
    yield b.fen(), move.uci()
    child = b.copy(stack=False)
    child.push(move)
    if child.is_checkmate():
        return
    replies = list(child.legal_moves)
    if depth < 3 or not replies:
        raise ValueError("missing terminal proof")
    for reply in replies:
        child.push(reply)
        yield from trace(child, depth - 2, proofs)
        child.pop()


def replay(source):
    player = strategy14.Player()
    for name in ("ladder", "ladder2"):
        for row in read(source / name / "positions.json"):
            b = chess.Board(row["fen"])
            m = player.choose(b)
            if player.last["reason"] == "terminal":
                yield "terminal", [(b.fen(), m.uci())]
            elif player.last["reason"] == "all_defenses":
                yield "proof", list(trace(b, player.last["depth"], player.proofs))
    for f in sorted((source / "arena").glob("game*/match.json")):
        game = read(f)
        if game["result"] != ("1-0" if game["tcfd_color"] == "white" else "0-1"):
            continue
        sequence = []
        board = chess.Board()
        for row in game["moves"]:
            if row["actor"] == "tcfd":
                sequence.append((board.fen(), row["uci"]))
            board.push_uci(row["uci"])
        yield "won", sequence


def key(board):
    # General symmetry exclusion only for dataset isolation. No oracle move lookup.
    return min(
        tuple(
            sorted(
                (p.color == board.turn, p.piece_type, t[s]) for s, p in board.piece_map().items()
            )
        )
        for t in ladder14.D4
    )


def examples(paths, excluded, seed):
    rng = random.Random(seed)
    seen = set()
    x, y = [], []
    kept = {}
    for kind, sequence in paths:
        for fen, uci in sequence:
            b = chess.Board(fen)
            k = key(b)
            if k in excluded or k in seen:
                continue
            chosen = chess.Move.from_uci(uci)
            choices = list(b.legal_moves)
            choices.remove(chosen)
            if not choices:
                continue
            seen.add(k)
            kept[kind] = kept.get(kind, 0) + 1
            b.push(chosen)
            good = strategy15.transition(b, chosen)
            b.pop()
            for alt in rng.sample(choices, min(len(choices), 8 if kind == "proof" else 4)):
                b.push(alt)
                x.extend([good, strategy15.transition(b, alt)])
                y.extend([1, 0])
                b.pop()
    return np.array(x, float), np.array(y), kept


def fit(paths, excluded, destination, seed):
    x, y, kept = examples(paths, excluded, seed)
    brain = Brain.compose(inputs=x.shape[1], actions=2, modules=(48,), seed=seed)
    initial = brain.accuracy(x, y)
    history = brain.fit(x, y, epochs=21, batch=128)
    destination.mkdir(exist_ok=True, parents=True)
    file = brain.save(destination / "path.npz")
    return dict(
        seed=seed,
        initial=initial,
        history=history,
        examples=len(x),
        kept=kept,
        excluded=len(excluded),
        model=digest(file),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="previous competition directory")
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    if (args.model / "path.npz").exists():
        parser.error("existing frozen model")
    start = time.process_time()
    if args.source:
        write(args.paths, list(replay(args.source)))
    replay_seconds = time.process_time() - start
    excluded = {key(chess.Board(row["fen"])) for p in args.exclude for row in read(p)}
    result = fit(read(args.paths), excluded, args.model, 1521)
    result.update(
        paths=digest(args.paths),
        blocklists=[digest(p) for p in args.exclude],
        replay_cpu_s=replay_seconds,
        total_cpu_s=time.process_time() - start,
    )
    write(args.model / "training.json", result)
    print(result)


if __name__ == "__main__":
    main()
