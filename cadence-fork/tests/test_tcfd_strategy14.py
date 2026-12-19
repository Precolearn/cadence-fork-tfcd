"""Offline checks of TCFD 14 on constructed boards and seeded legal moves.

All players receive synthetic memory explicitly. No match, puzzle, engine,
tablebase or saved failure history supplies moves or expected answers.
"""

import copy
import random
from pathlib import Path

import pytest

chess = pytest.importorskip("chess")


@pytest.fixture
def strategy(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import strategy14

    return strategy14


@pytest.fixture
def player(strategy):
    return strategy.Player(memory=strategy.strategy13.empty())


def snapshot(board):
    return (
        board.root().fen(),
        tuple(board.move_stack),
        board.fen(en_passant="fen", promoted=True),
        board.castling_rights,
    )


def child(board, move):
    result = board.copy(stack=False)
    result.push(move)
    return result


def mates(board):
    return {move for move in board.legal_moves if child(board, move).is_checkmate()}


def assert_finish_superset(strategy, board):
    assert board.is_valid()
    before = snapshot(board)
    actual = mates(board)
    candidates = list(strategy._possible_finish(board))
    assert len(candidates) == len(set(candidates))
    assert actual <= set(candidates) <= set(board.legal_moves), board.fen()
    assert snapshot(board) == before
    return actual


@pytest.mark.parametrize(
    ("fen", "winning_move"),
    [
        # Check along the relocated rook's file after castling.
        ("4rkr1/4p1p1/8/8/8/8/8/4K2R w K - 0 1", "e1g1"),
        # Both pawns disappear from the fifth rank in a single en passant capture.
        ("8/8/5R2/R2pP2k/5R2/8/8/K7 w - d6 0 2", "e5d6"),
        ("7k/5P2/6K1/8/8/8/8/8 w - - 0 1", "f7f8r"),
        ("7k/4Q3/6K1/8/8/8/8/8 w - - 0 1", "e7g7"),
    ],
)
def test_special_mates_and_colour_mirrors(strategy, player, fen, winning_move):
    original = chess.Board(fen)
    assert chess.Move.from_uci(winning_move) in mates(original)
    for board in (original, original.mirror()):
        before = snapshot(board)
        wins = assert_finish_superset(strategy, board)
        assert player.choose(board, budget=1) in wins
        assert snapshot(board) == before
        assert player.last["reason"] == "terminal"
        assert player.last["score"] == strategy.MATE - 1 and player.last["leaves"] == 0


def test_finish_filter_against_all_legal_moves_on_random_boards(strategy):
    rng = random.Random(14)
    board = chess.Board()
    for _ in range(96):
        if board.is_game_over():
            board = chess.Board()
        board.push(rng.choice(list(board.legal_moves)))
        assert_finish_superset(strategy, board)

    # Exercise the ray filter itself, not just the pawns/castling bypass.
    tested = winning = 0
    for _ in range(800):
        board = chess.Board.empty()
        symbols = "Kk" + rng.choice(("Q", "QR", "RN", "QB", "Qn", "RR", "RBb"))
        for sq, piece in zip(rng.sample(chess.SQUARES, len(symbols)), symbols, strict=True):
            board.set_piece_at(sq, chess.Piece.from_symbol(piece))
        if not board.is_valid():
            continue
        for position in (board, board.mirror()):
            winning += bool(assert_finish_superset(strategy, position))
            tested += 1
    assert tested >= 500 and winning > 0


def can_force(board, attacker, plies):
    """Independent full-width existential/universal check on small diagrams."""
    if board.is_checkmate():
        return board.turn != attacker
    if plies == 0 or board.is_stalemate() or board.is_insufficient_material():
        return False
    quantify = any if board.turn == attacker else all
    return quantify(can_force(child(board, m), attacker, plies - 1) for m in board.legal_moves)


@pytest.mark.parametrize(("king", "depth"), [("c6", 3), ("d5", 5), ("c4", 7)])
def test_returned_proof_covers_every_defence(player, king, depth):
    board = chess.Board("k7/8/8/8/8/8/3Q4/8 w - - 0 1")
    board.set_piece_at(chess.parse_square(king), chess.Piece(chess.KING, chess.WHITE))
    before = snapshot(board)
    move = player.choose(board)
    assert snapshot(board) == before
    assert player.last["reason"] == "all_defenses"
    assert player.last["depth"] == depth
    assert 0 < player.last["leaves"] <= player.budget
    assert not can_force(board, board.turn, depth - 2)
    assert can_force(child(board, move), board.turn, depth - 1)


def test_proof_cutoff_cannot_masquerade_as_a_completed_verdict(player):
    board = chess.Board("k7/8/8/8/8/8/5K2/1R6 w - - 0 1")
    before = snapshot(board)
    assert not can_force(board, board.turn, 3)
    assert player.choose(board, budget=101) in board.legal_moves
    key = board._transposition_key()
    assert player.proofs[key, 3] is None  # all candidate moves refuted
    assert (key, 5) not in player.proofs  # unfinished search
    assert player.last["reason"] == "prior" and player.last["leaves"] == 101
    assert snapshot(board) == before


def test_no_short_mate_and_partial_search_do_not_certify_a_win(strategy):
    # The budget covers leaf evaluations. Even a tiny budget still scans
    # immediate legal moves for terminals before consulting the learned prior.
    player = strategy.Player(memory=strategy.strategy13.empty(), budget=160)
    board = chess.Board()
    assert not can_force(board, board.turn, 3)
    for limit in (1, 19, 20, 21, 48, 160, 5000):
        before = snapshot(board)
        move = player.choose(board, budget=limit)
        assert move in board.legal_moves and snapshot(board) == before
        record = player.last
        assert record["move"] == move.uci() and record["reason"] in ("prior", "completed")
        assert abs(record["score"]) < strategy.MATE // 2
        assert 0 < record["leaves"] <= min(limit, player.budget)
        assert record["nodes"] >= record["leaves"]
        if limit <= 21:
            assert record["reason"] == "prior" and not record["iterations"]
        if record["iterations"]:
            depth, last, score, used = record["iterations"][-1]
            assert (depth, last, score) == (record["depth"], record["move"], record["score"])
            assert used <= record["leaves"]
    assert record["depth"] >= 2


def test_synthetic_memory_is_local_and_colour_relative(strategy, player):
    memory = strategy.strategy13.empty()
    memory["counts"][chess.QUEEN - 1] = 4
    original = copy.deepcopy(memory)
    adapted = strategy.Player(memory=memory)
    changed = [i for i in chess.PIECE_TYPES if adapted.values[i] != player.values[i]]
    assert changed == [chess.QUEEN] and adapted.values[chess.QUEEN] > player.values[chess.QUEEN]
    board = chess.Board("8/6k1/8/3q4/4P3/8/8/K7 w - - 0 1")
    for position in (board, board.mirror()):
        for agent, hits in ((player, 0), (adapted, 1)):
            move = agent.choose(position, budget=48)
            assert position.piece_type_at(move.to_square) == chess.QUEEN
            assert agent.last["hits"] == hits
    assert memory == original
    player.leaves = 0
    value = player._static(board)
    assert player._static(board.mirror()) == value
    board.turn = not board.turn
    assert board.is_valid() and player._static(board) == -value


def test_history_preserved_and_claimable_draw_refused(player):
    board = chess.Board()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
        board.push_uci(uci)
    before = snapshot(board)
    assert player.choose(board, budget=128) in board.legal_moves
    assert snapshot(board) == before
    for uci in ("g1f3", "g8f6", "f3g1"):
        board.push_uci(uci)
    assert board.can_claim_threefold_repetition() and not board.is_repetition()
    before = snapshot(board)
    with pytest.raises(ValueError, match="live"):
        player.choose(board)
    assert snapshot(board) == before


@pytest.mark.parametrize(
    "fen",
    [
        "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
        "7k/8/8/8/8/8/8/K7 w - - 0 1",
        "7k/8/8/8/8/8/8/KR6 w - - 99 71",
    ],
)
def test_terminal_and_claimable_positions_refused(player, fen):
    board = chess.Board(fen)
    assert board.is_valid() and board.outcome(claim_draw=True) is not None
    with pytest.raises(ValueError, match="live"):
        player.choose(board)


def test_invalid_budget_or_memory_rejected(strategy, player):
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            strategy.Player(memory=strategy.strategy13.empty(), budget=invalid)
        with pytest.raises(ValueError):
            player.choose(chess.Board(), budget=invalid)
    memory = strategy.strategy13.empty()
    memory["counts"][0] = True
    with pytest.raises(ValueError, match="memory"):
        strategy.Player(memory=memory)
