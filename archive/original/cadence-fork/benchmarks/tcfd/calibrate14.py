"""Estimate geometric influence under seeded self-play using only python-chess.

Sample both colours every eight plies. A controlled nonfriendly square gives
one unit of reach and an enemy target one additional unit. These are attack
maps (including pinned pieces), not legal captures or fitted winning odds.
Balance mean current influence with mean unblocked reach at the same sampled
squares via their geometric mean, so opening congestion alone does not set value.
The king's number describes reach only. Mate is a separate terminal outcome.
"""

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import chess


def observe(board, counts, reach, targets, potential):
    empty = chess.Board.empty()
    for colour in chess.COLORS:
        own, enemy = board.occupied_co[colour], board.occupied_co[not colour]
        for square in chess.scan_forward(own):
            i = board.piece_type_at(square) - 1
            attacks = board.attacks_mask(square)
            counts[i] += 1
            reach[i] += (attacks & ~own).bit_count()
            targets[i] += (attacks & enemy).bit_count()
            empty.set_piece_at(square, board.piece_at(square))
            potential[i] += empty.attacks_mask(square).bit_count()
            empty.remove_piece_at(square)


def choose(board, moves, rng, guided):
    if not guided or len(moves) == 1:
        return rng.choice(moves)

    def priority(move):
        capture = board.is_capture(move)
        board.push(move)
        replies = board.legal_moves.count()
        board.pop()
        return capture, -replies

    return max(rng.sample(moves, 2), key=priority)


def calibrate(seed=14, games=384, plies=128):
    if games < 2 or games % 2 or plies < 1:
        raise ValueError("expected an even game count and a positive ply cap")
    rng = random.Random(seed)
    counts, reach, targets, potential = ([0] * len(chess.PIECE_TYPES) for _ in range(4))
    outcomes = Counter()
    samples = 0
    for game in range(games):
        board = chess.Board()
        for ply in range(plies):
            moves = list(board.legal_moves)
            if not moves or board.is_insufficient_material():
                break
            if ply % 8 == 0:
                observe(board, counts, reach, targets, potential)
                samples += 1
            board.push(choose(board, moves, rng, game % 2))
        outcomes[board.result()] += 1
    means = [
        math.sqrt((r + t) * u) / n
        for r, t, u, n in zip(reach, targets, potential, counts, strict=True)
    ]
    values = [round(100 * x / min(means), 3) for x in means]
    summary = dict(
        seed=seed,
        games=games,
        uniform=games // 2,
        guided=games // 2,
        ply_cap=plies,
        sample_stride=8,
        samples=samples,
        results=dict(outcomes),
        counts=counts,
        reach=reach,
        targets=targets,
        potential=potential,
        chess=chess.__version__,
    )
    data = dict(values=values, summary=summary)
    payload = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    data["receipt"] = dict(
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        data_sha256=hashlib.sha256(payload).hexdigest(),
    )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("influence14.json"))
    args = parser.parse_args()
    result = calibrate()
    args.out.write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")
    print(result)
