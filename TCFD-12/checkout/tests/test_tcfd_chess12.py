"""Offline tests for Cadence chess, saved games and the opt-in xAI transport."""

import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

chess = pytest.importorskip("chess")
c = pytest.importorskip("benchmarks.tcfd.chess12")


@pytest.fixture
def player():
    return c.Player()


def position(*moves):
    board = chess.Board()
    for move in moves:
        c.play(board, move)
    return board


def test_motor_evaluation_is_causal_and_read_only(player, monkeypatch):
    board = chess.Board()
    original = c.state(board)
    assert player.training["mates"] > 0
    assert player.training["rows"] % 2 == 0
    assert player.training["training_accuracy"] > player.training["before"]
    first = player.choose(board)
    assert first in board.legal_moves and player.last["leaves"] == 400
    assert player.choose(board) == first == c.Player(21).choose(board)
    assert c.state(board) == original
    # Reverse the actual settled motor preference while retaining the identical search.
    score = c._score
    monkeypatch.setattr(c, "_score", lambda brain, rows: -score(brain, rows))
    assert player.choose(board) != first
    assert c.state(board) == original


def test_unqualified_private_branch_cannot_play(player, monkeypatch):
    monkeypatch.setattr(
        player.brain, "imagine", lambda _: [SimpleNamespace(qualified=np.array([False]))]
    )
    board = chess.Board()
    with pytest.raises(RuntimeError):
        player.choose(board)
    assert not board.move_stack


def test_mate_in_one_from_black_and_finished_game(player):
    board = position("f2f3", "e7e5", "g2g4")
    move = player.choose(board)
    assert move.uci() == "d8h4"
    c.play(board, move.uci())
    view = c.state(board)
    assert view["result"] == "0-1" and view["termination"] == "checkmate"
    assert not view["legal"] and not view["prompt"] and view["san"][-1] == "Qh4#"
    with pytest.raises(ValueError):
        player.choose(board)
    with pytest.raises(ValueError):
        c.play(board, "e1f2")
    record = chess.pgn.read_game(io.StringIO(c.pgn(board)))
    assert record.headers["Result"] == "0-1"
    assert list(record.mainline_moves()) == board.move_stack


def test_draw_policy_uses_history_and_fifty_moves():
    board = position("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1")
    assert c.state(board)["termination"] == "threefold_repetition"
    assert not c.state(chess.Board(board.fen()))["over"]
    # The next legal move would permit a claim, so the match has already stopped.
    assert "1/2-1/2" in c.pgn(board)
    board = chess.Board("7k/8/8/8/8/8/R7/K7 w - - 100 87")
    assert c.state(board)["termination"] == "fifty_moves"
    assert c.state(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"))["termination"] == "stalemate"


def test_en_passant_castling_promotion_and_pgn():
    board = position("e2e4", "a7a5", "e4e5", "d7d5")
    assert "d6" in c.relay_prompt(board)
    single = c.state(position("e2e4"))
    assert "e3" in single["fen"] and single["fen"] in single["prompt"]
    c.play(board, "e5d6")
    assert board.piece_at(chess.D5) is None and c.state(board)["san"][-1] == "exd6"
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    with pytest.raises(ValueError):
        c.play(board, "e1h1")
    c.play(board, "e1g1")
    c.play(board, "e8c8")
    assert c.state(board)["san"] == ["O-O", "O-O-O"]
    board = chess.Board("7k/P7/8/8/8/8/8/7K w - - 0 1")
    assert {f"a7a8{suffix}" for suffix in "qrbn"} <= set(c.state(board)["legal"])
    with pytest.raises(ValueError):
        c.play(board, "a7a8")
    c.play(board, "a7a8n")
    assert board.piece_type_at(chess.A8) == chess.KNIGHT
    record = chess.pgn.read_game(io.StringIO(c.pgn(board)))
    assert record.end().board().fen() == board.fen()


@pytest.mark.parametrize("invalid", ["e2e5", "0000", "e2e4 d7d5", "e2e4!", "e4", "e7e5", None])
def test_relay_never_guesses(invalid):
    board = chess.Board()
    with pytest.raises(ValueError):
        c.play(board, invalid)
    assert board.fen() == chess.STARTING_FEN and not board.move_stack


def test_resumable_local_game(tmp_path, monkeypatch):
    def forbidden(*args):
        pytest.fail("offline game must not access the network")

    monkeypatch.setattr(c.urllib.request, "build_opener", forbidden)
    a, b = (tmp_path / name for name in ("original.pgn", "resumed.pgn"))
    assert c.main(["--opponent", "local", "--out", str(a), "--max-plies", "6"]) == 0
    assert c.main(["--opponent", "local", "--out", str(b), "--max-plies", "3"]) == 0
    assert c.main(["--opponent", "local", "--resume", str(b), "--max-plies", "3"]) == 0
    original = a.read_bytes()
    assert b.read_bytes() == original and c.resume(b)[0].ply() == 6
    assert c.main(["--opponent", "local", "--out", str(a)]) == 1
    assert a.read_bytes() == original
    assert c.main(["--resume", str(b), "--opponent", "relay"]) == 1
    b.write_bytes(original + b"invalid")
    with pytest.raises(ValueError):
        c.resume(b)


def test_manual_relay_pause_reject_and_resume(tmp_path, monkeypatch):
    output = tmp_path / "relay.pgn"
    answers = iter(["bad reply", "e7e5", "pause"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert c.main(["--opponent", "relay", "--out", str(output)]) == 0
    board, _, black = c.resume(output)
    assert board.ply() == 3 and board.move_stack[1].uci() == "e7e5"
    assert black == "Manual relay" and c.relay_prompt(board).startswith("Standard chess.")


def mock_api(monkeypatch, content, seen):
    def request(req, timeout):
        seen.append(req)
        assert timeout == 20
        assert req.full_url == "https://api.x.ai/v1/chat/completions"
        assert req.get_header("Authorization") == "Bearer fake-key"
        payload = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
        stream = io.BytesIO(json.dumps(payload).encode())
        stream.status = 200
        return stream

    def factory(handler):
        assert handler.redirect_request() is None
        return SimpleNamespace(open=request)

    monkeypatch.setenv("XAI_API_KEY", "fake-key")
    monkeypatch.setattr(c.urllib.request, "build_opener", factory)


def test_api_requires_explicit_flags_and_credential(monkeypatch, tmp_path):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.setattr(c.urllib.request, "build_opener", lambda *_: pytest.fail("no request"))
    for args in [["--grok"], ["--model", "fake"], ["--grok", "--opponent", "local"]]:
        with pytest.raises(SystemExit):
            c.main(args)
    assert c.main(["--grok", "--model", "fake", "--out", str(tmp_path / "x.pgn")]) == 1
    assert not list(tmp_path.iterdir())


def test_api_bounded_one_call_and_no_secrets(tmp_path, monkeypatch):
    seen = []
    mock_api(monkeypatch, "e7e5", seen)
    out, data = tmp_path / "game.pgn", tmp_path / "game.json"
    assert c.main(["--grok", "--model", "fake", "--out", str(out), "--json", str(data)]) == 0
    assert len(seen) == 1
    record = json.loads(data.read_bytes())
    assert record["requests"] == 1 and record["ply"] == 3 and record["result"] == "*"
    payload = json.loads(seen[0].data)
    assert payload["messages"] == [
        {"role": "user", "content": c.relay_prompt(position(record["moves"][0]))}
    ]
    assert b"fake-key" not in data.read_bytes() + out.read_bytes() + seen[0].data


@pytest.mark.parametrize("content", ["e7e6 or e7e5", "e2e4", "0000", None, "x" * 66000])
def test_failed_api_response_leaves_last_legal_checkpoint(tmp_path, monkeypatch, capsys, content):
    seen = []
    mock_api(monkeypatch, content, seen)
    output = tmp_path / "pending.pgn"
    assert c.main(["--grok", "--model", "fake", "--out", str(output)]) == 1
    assert len(seen) == 1 and c.resume(output)[0].ply() == 1
    captured = capsys.readouterr()
    assert "fake-key" not in captured.err + captured.out


def test_timeout_is_private_and_no_retry(monkeypatch):
    seen = []
    monkeypatch.setenv("XAI_API_KEY", "fake-key")

    def timeout(request, **options):
        seen.append((request, options))
        raise TimeoutError("sensitive details")

    monkeypatch.setattr(c.urllib.request, "build_opener", lambda _: SimpleNamespace(open=timeout))
    board = position("e2e3")
    with pytest.raises(RuntimeError) as error:
        c.grok_move(board, "fake")
    assert "sensitive" not in str(error.value)
    assert len(seen) == 1 and board.ply() == 1
