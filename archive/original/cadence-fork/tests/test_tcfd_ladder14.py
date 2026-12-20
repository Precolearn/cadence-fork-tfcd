"""Independent checks of the offline KQK benchmark and blind grader."""

import json
from collections import Counter

import pytest

chess = pytest.importorskip("chess")
ladder = pytest.importorskip("benchmarks.tcfd.ladder14")


@pytest.fixture(scope="module")
def table():
    return ladder.solve()


def test_complete_distances_and_draws(table):
    distance, choices = table
    assert len(choices) == 18081
    assert len(distance) == 43241
    assert max(distance.values()) == 20
    # The defender can capture an unprotected queen.
    triple = ladder.canonical(chess.H8, chess.B1, chess.A1)
    assert (triple, False) not in distance
    # Stalemate must not be a zero-ply mate.
    triple = ladder.canonical(chess.C3, chess.C2, chess.A1)
    assert (triple, False) not in distance
    # Check the defender recurrence independently, pushing real chess moves.
    for (triple, attack), plies in distance.items():
        if attack:
            best = min(distance.get(child, 100) for _, child in choices[triple])
            assert plies == best + 1
            continue
        board = ladder.board_for(triple)
        board.turn = chess.BLACK
        if plies == 0:
            assert board.is_checkmate()
            continue
        replies = []
        for move in board.legal_moves:
            board.push(move)
            assert board.queens
            key = ladder.canonical(*ladder.triple_for(board))
            replies.append(distance[key, True])
            board.pop()
        assert plies == 1 + max(replies)


def test_blind_sets(table, tmp_path):
    distance, choices = table
    pool = ladder.pools(distance, choices)
    assert [len(group) for group in pool.values()] == [182, 370, 580, 1105]
    first = ladder.sample(pool, 1421)
    ladder.write_set(tmp_path, first)
    positions = json.loads((tmp_path / "positions.json").read_text())
    assert positions == [dict(id=r["id"], fen=r["fen"]) for r in first]
    assert first == ladder.sample(pool, 1421) == json.loads((tmp_path / "truth.json").read_text())
    with pytest.raises(FileExistsError):
        ladder.write_set(tmp_path, first)
    seen = set()
    for rows in [first, ladder.sample(pool, 1432, positions)]:
        assert [r["id"] for r in rows] == list(range(1, 81))
        counts = Counter()
        for row in rows:
            board = chess.Board(row["fen"])
            assert board.is_valid() and not board.is_game_over()
            counts[row["depth"], board.turn] += 1
            key = ladder.canonical(*ladder.triple_for(board))
            assert key not in seen
            seen.add(key)
            scores = {}
            for move in board.legal_moves:
                board.push(move)
                child = ladder.canonical(
                    board.king(not board.turn), chess.lsb(board.queens), board.king(board.turn)
                )
                scores[move.uci()] = 1 + distance.get((child, False), 100)
                board.pop()
            assert min(scores.values()) == row["depth"]
            assert [m for m, d in scores.items() if d == row["depth"]] == [row["uci"]]
        assert counts == {(d, side): 10 for d in ladder.DEPTHS for side in (False, True)}


def test_grading_keeps_illegal_answers_and_rejects_duplicate_ids(table):
    rows = ladder.sample(ladder.pools(*table), 1421)
    answers = [r["uci"] for r in rows]
    assert ladder.grade(rows, answers)["correct"] == 80
    answers[0] = "0000"
    answers[1] = next(
        m.uci() for m in chess.Board(rows[1]["fen"]).legal_moves if m.uci() != answers[1]
    )
    submitted = [dict(id=i, uci=m) for i, m in enumerate(answers, 1)][::-1]
    score = ladder.grade(rows, submitted)
    assert (score["correct"], score["legal"], score["total"]) == (78, 79, 80)
    assert sum(group["correct"] for group in score["by_depth"].values()) == 78
    for bad in (answers[1:], submitted + [submitted[-1]], submitted[:-1] + [submitted[0]]):
        with pytest.raises(ValueError):
            ladder.grade(rows, bad)
