"""Blind first-move KQK benchmark. Only positions.json goes to the player.

Generation exhausts both turns of legal KQK with fresh clocks, modulo board
symmetries and color exchange. python-chess supplies only chess rules.
"""

import argparse
import json
import random
from collections import defaultdict, deque
from pathlib import Path

import chess

DEPTHS = (1, 3, 5, 7)
# Reflect files and ranks independently, with or without transpose.
D4 = [
    tuple((chess.square(s >> 3, s & 7) if transpose else s) ^ flips for s in range(64))
    for transpose in (False, True)
    for flips in (0, 7, 56, 63)
]


def canonical(king, queen, lone):
    return min((t[king], t[queen], t[lone]) for t in D4)


def board_for(triple, attacker=chess.WHITE):
    king, queen, lone = triple
    board = chess.Board.empty()
    board.turn = attacker
    for square, piece, side in [
        (king, chess.KING, attacker),
        (queen, chess.QUEEN, attacker),
        (lone, chess.KING, not attacker),
    ]:
        board.set_piece_at(square, chess.Piece(piece, side))
    return board


def triple_for(board):
    color = board.turn
    return board.king(color), chess.lsb(board.queens), board.king(not color)


def solve():
    """Back-propagate exact distances to mate from checkmates.

    FIFO visits nodes in nondecreasing plies. Attacker takes the first
    winning child. Defender needs *all* replies to lose and takes the last.
    A queen capture counts toward the degree but never enters the queue.
    Stalemates and any remaining unmarked states are draws. Keep parallel
    edges since distinct moves can reach the same orbit.
    """
    parents = defaultdict(list)
    pending = {}
    distance = {}
    queue = deque()
    choices = defaultdict(list)
    for king in range(64):
        if king != min(t[king] for t in D4):
            continue
        for queen in range(64):
            for lone in range(64):
                triple = (king, queen, lone)
                if len(set(triple)) < 3 or triple != canonical(*triple):
                    continue
                board = board_for(triple)
                for attack in (False, True):
                    board.turn = attack
                    if not board.is_valid():
                        continue
                    node = (triple, attack)
                    moves = list(board.legal_moves)
                    if not attack:
                        pending[node] = len(moves)
                        if not moves and board.is_check():
                            distance[node] = 0
                            queue.append(node)
                    for move in moves:
                        src, dst = move.from_square, move.to_square
                        if attack:
                            child = (
                                canonical(dst, queen, lone)
                                if src == king
                                else canonical(king, dst, lone)
                            )
                            choices[triple].append((move, (child, False)))
                        elif dst == queen:
                            continue
                        else:
                            child = canonical(king, queen, dst)
                        parents[child, not attack].append(node)

    while queue:
        child = queue.popleft()
        for node in parents[child]:
            if node in distance:
                continue
            if not node[1]:
                pending[node] -= 1
                if pending[node]:
                    continue
            distance[node] = distance[child] + 1
            queue.append(node)
    return distance, choices


def pools(distance, choices):
    result = {d: [] for d in DEPTHS}
    for triple, edges in choices.items():
        depth = distance.get((triple, True))
        if depth in result:
            best = [move for move, child in edges if distance.get(child) == depth - 1]
            if len(best) == 1:
                result[depth].append((triple, best[0]))
    return result


def sample(pool, seed, excluded=()):
    rng = random.Random(seed)
    blocked = {canonical(*triple_for(chess.Board(row["fen"]))) for row in excluded}
    rows = []
    for depth in DEPTHS:
        candidates = [case for case in pool[depth] if case[0] not in blocked]
        for i, (triple, move) in enumerate(rng.sample(candidates, 20)):
            t = rng.choice(D4)
            board = board_for(tuple(t[s] for s in triple), attacker=i % 2 == 0)
            answer = chess.Move(t[move.from_square], t[move.to_square])
            rows.append(dict(fen=board.fen(), depth=depth, uci=answer.uci()))
    rng.shuffle(rows)
    return [dict(id=i, **row) for i, row in enumerate(rows, 1)]


def write_set(directory, rows):
    directory.mkdir(exist_ok=True, parents=True)
    positions = [dict(id=row["id"], fen=row["fen"]) for row in rows]
    for file, data in [("truth.json", rows), ("positions.json", positions)]:
        with (directory / file).open("x") as stream:
            print(json.dumps(data, indent=2), file=stream)


def generate(directory, seed, exclude):
    pool = pools(*solve())
    print("Unique shortest-move orbits", {d: len(group) for d, group in pool.items()})
    excluded = [] if exclude is None else json.loads(exclude.read_text())
    write_set(directory, sample(pool, seed, excluded))


def grade(rows, answers):
    """Score the unique fastest first move. Every case counts, including illegal moves."""
    if not isinstance(answers, list):
        raise ValueError("expected a JSON list")
    if all(isinstance(a, str) for a in answers):
        answers = [dict(id=i, uci=a) for i, a in enumerate(answers, 1)]
    ids = list(range(1, len(rows) + 1))
    if (
        [row["id"] for row in rows] != ids
        or not all(
            isinstance(a, dict) and type(a.get("id")) is int and isinstance(a.get("uci"), str)
            for a in answers
        )
        or sorted(a["id"] for a in answers) != ids
    ):
        raise ValueError("expected exactly one UCI string per ID")
    submitted = {a["id"]: a for a in answers}
    cases = []
    for row in rows:
        answer = submitted[row["id"]]
        if answer.get("fen", row["fen"]) != row["fen"]:
            raise ValueError("answer FEN differs from test position")
        choice = answer["uci"]
        legal = {m.uci() for m in chess.Board(row["fen"]).legal_moves}
        cases.append(
            dict(**row, answer=choice, legal=choice in legal, correct=choice == row["uci"])
        )

    def count(group):
        return dict(
            total=len(group),
            legal=sum(c["legal"] for c in group),
            correct=sum(c["correct"] for c in group),
        )

    by_depth = {d: count([c for c in cases if c["depth"] == d]) for d in DEPTHS}
    return dict(**count(cases), by_depth=by_depth, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True, help="directory containing both files")
    parser.add_argument("--seed", type=int, default=1421)
    parser.add_argument("--exclude", type=Path, help="earlier positions.json to exclude")
    parser.add_argument("--answers", type=Path, help="grade JSON list of UCI strings or {id,uci}")
    args = parser.parse_args()
    if args.answers is None:
        generate(args.dir, args.seed, args.exclude)
    else:
        rows = json.loads((args.dir / "truth.json").read_text())
        positions = json.loads((args.dir / "positions.json").read_text())
        if [dict(id=r["id"], fen=r["fen"]) for r in rows] != positions:
            raise ValueError("answer key and test positions differ")
        print(json.dumps(grade(rows, json.loads(args.answers.read_text())), indent=2))


if __name__ == "__main__":
    main()
