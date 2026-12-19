"""Deterministic referee, attribution and censoring checks for TCFD 12."""

import json
from contextlib import nullcontext

import pytest

chess = pytest.importorskip("chess")
j = pytest.importorskip("benchmarks.tcfd.judge12")


def _decision(ply, loss, fen=None, move="e2e3"):
    return dict(
        ply=ply,
        side="white" if ply % 2 else "black",
        loss_cp=loss,
        fen=fen or f"position-{ply} w KQkq - 0 1",
        uci=move,
    )


def test_windows_follow_actor_not_opponent_and_skip_forced_choices():
    rows = [
        _decision(1, 150),
        _decision(2, 900),
        _decision(3, 0),
        _decision(4, 50),
        _decision(5, None),
        _decision(6, 51),
        _decision(7, 0),
        _decision(8, 0),
        _decision(9, 0),
        _decision(10, 160),
        _decision(11, 150),
    ]
    totals = j.summarize(rows)
    assert totals["white"] == {
        "planning": [2, 2],
        "memory": [0, 0],
        "counterfactual": [3, 5],
        "recovery": [1, 1],
    }
    assert totals["black"]["planning"] == [0, 2]
    assert totals["black"]["recovery"] == [0, 1]
    assert totals["black"]["counterfactual"] == [2, 5]
    assert rows[0]["recovery"] is True
    assert rows[-1]["recovery"] is None


@pytest.mark.parametrize(
    ("previous", "same", "loss", "ok"),
    [
        (50, True, 50, True),
        (50, False, 40, False),
        (51, True, 20, False),
        (51, False, 50, True),
        (160, False, 51, False),
    ],
)
def test_memory_requires_matching_context_and_previous_action(previous, same, loss, ok):
    rows = [
        _decision(1, previous, "pos w KQ - 0 1"),
        _decision(3, 0, "pos w K - 1 2"),
        _decision(5, 0, "pos w KQ d6 0 3"),
        _decision(7, loss, "pos w KQ - 2 4", "e2e3" if same else "e2e4"),
    ]
    assert j.summarize(rows)["white"]["memory"] == [int(ok), 1]
    assert rows[-1]["previous_ply"] == 1


class Referee:
    id = {"name": "Fixture"}

    def __init__(self):
        self.calls = []

    def configure(self, options):
        assert options == {"Threads": 1, "Hash": 16}

    def analysis(self, board, limit, *, root_moves, game):
        self.calls.append((root_moves, limit.nodes, game))
        # The engine reports from White's perspective even if Black is playing.
        cp = 0 if root_moves[0].uci() == "g8f6" else 80
        info = {
            "score": chess.engine.PovScore(chess.engine.Cp(cp), chess.WHITE),
            "nodes": 900,
            "pv": root_moves[:1],
        }
        return nullcontext(
            [
                info,
                dict(
                    info,
                    upperbound=True,
                    nodes=1002,
                    score=chess.engine.PovScore(chess.engine.Cp(1), chess.WHITE),
                ),
            ]
        )


def test_independent_alternative_and_equal_budgets_black_pov():
    board = chess.Board()
    board.push_uci("e2e3")
    snapshot = board.copy()
    ref = Referee()

    def nominate_knight(ref, position, choices, nodes):
        choices.sort(key=lambda m: m.uci() != "g8f6")
        return original(ref, position, choices, nodes)

    original = j._search
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(j, "_search", nominate_knight)
        row = j._row(ref, board, chess.Move.from_uci("e7e5"), 1000)
    assert board == snapshot and board.move_stack == snapshot.move_stack
    assert row["actual_cp"] == -80 and row["alternative_cp"] == 0 and row["loss_cp"] == 80
    assert row["alternative"] == "Nf6"
    assert len(ref.calls) == 3
    assert len({call[2] for call in ref.calls}) == 3
    assert all(call[1] == 1000 for call in ref.calls)
    assert ref.calls[1][0][0] not in ref.calls[0][0]
    assert ref.calls[2][0][0] in ref.calls[0][0]
    assert row["branches"]["actual"]["nodes"] == 1002
    assert row["branches"]["actual"]["score_nodes"] == 900


def test_forced_move_does_not_inflate_success_and_terminal_is_exact():
    forced = chess.Board("k7/2R5/2K5/8/8/8/8/8 b - - 0 1")
    row = j._row(None, forced, next(iter(forced.legal_moves)), 1000)
    assert row["loss_cp"] is None
    assert all(c == [0, 0] for r in j.summarize([row]).values() for c in r.values())
    game = chess.Board()
    for move in ("f2f3", "e7e5", "g2g4"):
        game.push_uci(move)
    assert j._probe(None, game, game.parse_uci("d8h4"), 1000)["cp"] == j.MATE
    game = chess.Board()
    for move in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6"):
        game.push_uci(move)
    result = j._probe(None, game, game.parse_uci("f3g1"), 1000)
    assert result["cp"] == 0 and result["terminal"] == "threefold_repetition"


def test_cli_validates_checkpoint_does_not_overwrite_or_send_secrets(tmp_path, monkeypatch):
    path = tmp_path / "game.pgn"
    out = tmp_path / "report.json"
    ref = Referee()

    def fake_engine(executable, **kwargs):
        assert "XAI_API_KEY" not in kwargs["env"]
        assert executable == str(path)
        return nullcontext(ref)

    monkeypatch.setenv("XAI_API_KEY", "do-not-pass")
    monkeypatch.setattr(j, "find_engine", lambda _: str(path))
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", fake_engine)
    board = chess.Board()
    board.push_uci("e2e3")
    path.write_text(j.chess12.pgn(board, black="Local random"))
    args = [str(path), "--out", str(out)]
    j.main(args)
    parsed = json.loads(out.read_text())
    assert parsed["players"]["black"] == "Local random" and parsed["result"] == "*"
    assert parsed["summary"]["black"]["counterfactual"] == [0, 0]
    assert "do-not-pass" not in out.read_text()
    with pytest.raises(SystemExit):
        j.main(args)
    path.write_text(path.read_text() + "extra")
    with pytest.raises(ValueError):
        j.evaluate(path)
    assert len(ref.calls) == 3


def test_invalid_engine_input_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        j.find_engine(tmp_path / "missing")
    with pytest.raises(ValueError):
        j.evaluate(None, nodes=0)
    ref = Referee()
    ref.analysis = lambda *a, **k: nullcontext([])
    with pytest.raises(ValueError):
        j._search(ref, chess.Board(), [], 1000)
