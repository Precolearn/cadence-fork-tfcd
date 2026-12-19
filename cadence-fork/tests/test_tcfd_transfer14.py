"""Paired predictions and post-game scoring with mocked players and no real engine."""

import json
from types import SimpleNamespace

import pytest

chess = pytest.importorskip("chess")
t = pytest.importorskip("benchmarks.tcfd.transfer14")


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("no real referee or player may start")

    monkeypatch.setattr(t.chess.engine.SimpleEngine, "popen_uci", blocked)
    monkeypatch.setattr(t.strategy13, "Player", blocked)
    monkeypatch.setattr(t.strategy14, "Player", blocked)
    monkeypatch.setattr(t.arena14, "IDS", range(1, 3))
    monkeypatch.setattr(t.review14, "COUNT", 2)
    monkeypatch.setattr(t, "ROUNDS", (1, 2))
    monkeypatch.setattr(t.arena14, "OPENINGS", (("Mock", "f2f3 e7e5"),))


def _save(root, n, complete=True):
    folder = root / f"game{n}"
    folder.mkdir(parents=True)
    a = t.arena14
    data = dict(**a._identity(n), moves=[], created=0, resignation=None)
    board = chess.Board()
    for uci in ("f2f3", "e7e5"):
        a._append(data, board, board.parse_uci(uci), "opening", 0, 0)
    for uci in ("g2g4", "d8h4") if complete else ("g2g4",):
        actor = "tcfd" if a._tcfd(data, board) else "agent"
        a._append(data, board, board.parse_uci(uci), actor, 1, 1)
    a._publish(root, data, board, "moved")
    return folder


class Fake:
    def __init__(self, old_leaves=10):
        self.calls = []
        self.old_leaves = old_leaves

    def choose(self, board, *, budget=None):
        self.calls.append((board.ply(), budget))
        move = next(iter(board.legal_moves))
        self.last = dict(move=move.uci(), leaves=budget or self.old_leaves, depth=2, hits=0)
        return move


def test_prediction_mode_is_incremental_and_blind_to_scores(tmp_path, monkeypatch):
    root = tmp_path / "arena"
    first = _save(root, 1, False)
    second = _save(root, 2, False)
    (second / "judge.json").write_text("not a readable report")
    (first / "game.pgn").write_text("not needed for prediction")
    out = tmp_path / "transfer.json"
    old, new = Fake(), Fake()
    monkeypatch.setattr(t, "_players", lambda: (old, new))
    args = ["--dir", str(root), "--out", str(out), "--predict"]
    t.main(args)
    t.main(args)
    assert old.calls == [(2, None)] and new.calls == [(2, 3239), (2, 10)]
    assert not out.exists()
    assert not (first / "judge.json").exists()
    assert (second / "judge.json").read_text() == "not a readable report"
    item = tmp_path / "transfer.predictions" / "game2-r1.json"
    data = json.loads(item.read_text())
    assert "agent" not in data["choices"]
    data["choices"]["13"]["uci"] = "g2g4"
    item.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="damaged"):
        t.predict(root, item.parent)


def test_full_budget_counts_once():
    old, new = Fake(4500), Fake()
    choices = t._predict(chess.Board(), old, new)
    assert choices["14_capped"] == choices["14"]
    assert new.calls == [(0, 3239)]


def _score(board, move, loss):
    alt = next(m for m in board.legal_moves if m != move)
    branches = dict(
        actual=dict(uci=move.uci(), cp=0, nodes=20),
        alternative=dict(uci=alt.uci(), cp=loss, nodes=20),
        nomination=dict(uci=alt.uci(), cp=loss, nodes=20),
    )
    return dict(
        ply=board.ply() + 1,
        side="white" if board.turn else "black",
        fen=board.fen(),
        san=board.san(move),
        uci=move.uci(),
        legal_count=board.legal_moves.count(),
        alternative=board.san(alt),
        actual_cp=0,
        alternative_cp=loss,
        loss_cp=loss,
        branches=branches,
    )


def test_all_predictions_precede_first_rating_and_archives_are_reused(tmp_path, monkeypatch):
    root = tmp_path / "arena"
    folder = _save(root, 1)
    _save(root, 2)
    old, new = Fake(), Fake()
    monkeypatch.setattr(t, "_players", lambda: (old, new))
    monkeypatch.setattr(t.judge12, "find_engine", lambda path: __file__)
    monkeypatch.setattr(t.review14, "_engine", lambda *args: SimpleNamespace(id={"name": "mock"}))
    board = chess.Board()
    for m in ("f2f3", "e7e5", "g2g4"):
        board.push_uci(m)
    row = _score(board, board.parse_uci("d8h4"), 0)
    review = dict(
        format=t.review14.CACHE,
        engine="mock",
        engine_sha256=t.compare13._sha(t.Path(__file__)),
        chess=chess.__version__,
        nodes_per_search=3000,
        threads=1,
        hash_mib=16,
        pgn_sha256=t.compare13._sha(folder / "game.pgn"),
        ledger_sha256=t.compare13._sha(folder / "match.json"),
        rows=[None, None, None, row],
    )
    review["checksum"] = t.review14._digest(review)
    (folder / "judge.json").write_text(json.dumps(review))
    archive = t._archived
    calls = []

    def checked_archive(*args):
        assert len(old.calls) == 2 and len(new.calls) == 4
        return archive(*args)

    def rate(ref, board, move, nodes):
        assert nodes == 3000 and move.uci() != "d8h4"
        calls.append((board.ply(), move.uci()))
        return _score(board, move, 150 if move.uci() == "g2g4" else 50)

    monkeypatch.setattr(t, "_archived", checked_archive)
    monkeypatch.setattr(t.judge12, "_row", rate)
    output = tmp_path / "transfer.json"
    args = ["--dir", str(root), "--out", str(output)]
    t.main(args + ["--predict"])
    assert not calls
    t.main(args)
    result = json.loads(output.read_bytes())
    assert result["summary"]["13"]["success"] == [2, 2]
    assert result["summary"]["13"]["leaves"] == 20
    assert result["summary"]["14_capped"]["leaves"] == 20
    assert result["summary"]["14"]["leaves"] == 6478
    assert result["summary"]["agent"]["success"] == [1, 2]
    assert result["summary"]["agent"]["major"] == [1, 2]
    assert result["summary"]["agent"]["leaves"] is None
    assert result["by_round"]["2"]["13"]["success"] == [0, 0]
    assert result["by_color"]["white"]["agent"]["major"] == [1, 1]
    assert result["work"] == dict(
        eligible=2, forced=0, unavailable=2, unique_candidates=4, new_ratings=3, engine_nodes=180
    )
    assert len(calls) == 3 and not (root / "game2" / "judge.json").exists()
    assert json.loads((folder / "judge.json").read_text()) == review


def test_incomplete_series_cannot_access_judge(tmp_path, monkeypatch):
    root = tmp_path / "arena"
    _save(root, 1)
    _save(root, 2, False)
    monkeypatch.setattr(t, "_score", lambda *a: pytest.fail("must not score an active series"))
    with pytest.raises(ValueError, match="not complete"):
        t.evaluate(root, tmp_path / "predictions")
    (root / "status.json").write_text('{"state":"waiting"}')
    with pytest.raises(ValueError, match="not finished"):
        t.evaluate(root, tmp_path / "predictions")
    assert not (tmp_path / "predictions").exists()


def test_zero_budget_only_for_terminal_moves():
    board = chess.Board()
    for move in ("f2f3", "e7e5", "g2g4"):
        board.push_uci(move)
    choices = {
        "13": dict(uci="d8h4", leaves=0),
        "14": dict(uci="d8h4", leaves=0, budget=3239),
        "14_capped": dict(uci="d8h4", leaves=0, budget=1),
    }
    t._check(choices, board)
    choices["14_capped"]["uci"] = "a7a6"
    with pytest.raises(ValueError, match="terminal"):
        t._check(choices, board)
    choices["14_capped"]["leaves"] = 2
    with pytest.raises(ValueError, match="exceeded"):
        t._check(choices, board)


def test_forced_agent_moves_are_excluded(tmp_path):
    board = chess.Board()
    steps = []
    # Qh5+ forces ...g6.
    for uci in ("e2e4", "f7f6", "d1h5"):
        board.push_uci(uci)
        steps.append(dict(actor="opening", round=0))
    assert board.legal_moves.count() == 1
    board.push(next(iter(board.legal_moves)))
    steps.append(dict(actor="agent", round=1))
    inputs = {1: (dict(id=1, moves=steps), board)}
    result, _ = t._collect(inputs, tmp_path)
    assert result["forced"] == [[1, 1]] and not result["rows"]
