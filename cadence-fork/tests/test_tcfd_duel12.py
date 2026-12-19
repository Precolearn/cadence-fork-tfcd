"""Public moves must come from the player whose turn it is. No automatic fallback."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

chess = pytest.importorskip("chess")
d = pytest.importorskip("benchmarks.tcfd.duel12")


@pytest.fixture
def folder(tmp_path, monkeypatch):
    class FakeWhite:
        def __init__(self, seed):
            assert seed == 21

        def choose(self, board):
            assert board.turn
            self.last = {"leaves": 14}
            return board.parse_uci({0: "f2f3", 2: "g2g4"}[board.ply()])

    monkeypatch.setattr(d.rules, "Player", FakeWhite)
    monkeypatch.setattr(d.store.grok12, "_exchange", lambda *a: pytest.fail("charged"))
    d.prepare(tmp_path)
    return tmp_path


def test_live_agent_vs_white(folder, capsys):
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(d.play, folder, 0)
        d.read_turn(folder, timeout=5)
        assert "thinking ply 1" in capsys.readouterr().out
        try:
            with pytest.raises(ValueError, match="turn"):
                d.submit(folder, 3, "e7e5")
            with pytest.raises(ValueError):
                d.submit(folder, 1, "a7a1")
            assert not d._reply_file(folder, 1).exists()
            d.submit(folder, 1, "e7e5")
            d.read_turn(folder, after=1, timeout=5)
            assert "thinking ply 3" in capsys.readouterr().out
            d.submit(folder, 3, "d8h4")
            result.result(timeout=5)
        finally:
            # Release a waiting fixture if a turn assertion fails.
            for i in [1, 3]:
                if not d._reply_file(folder, i).exists():
                    d.store.write(d._reply_file(folder, i), "bad")
    data, board = d._load(folder)
    assert data["state"] == "over" and board.is_checkmate()
    assert [m["leaves"] for m in data["moves"]] == [14, None, 14, None]
    assert data["requests"] == [] and data["model"] is None
    replay, seed, black = d.rules.resume(folder / "game.pgn")
    assert replay.move_stack == board.move_stack and black == d.store.AGENT and seed == 21
    d.play(folder, 0)
    assert d.verify(folder) == dict(white=2, black=2, result="0-1")
    d._reply_file(folder, 1).write_text("e7e6")
    with pytest.raises(ValueError, match="mismatch"):
        d.verify(folder)
    with pytest.raises(ValueError):
        d.submit(folder, 5, "d8h4")


def test_no_cross_mode_or_double_move(folder):
    with pytest.raises(ValueError):
        d.prepare(folder)
    with pytest.raises(ValueError):
        d.store.run(folder, resume=True)
    with pytest.raises(ValueError):
        d.submit(folder, 0, "e2e3")
    data, board = d._load(folder)
    board.push_uci("f2f3")
    data["moves"].append({"uci": "f2f3"})
    d._publish(folder, data, board, "thinking")
    d.submit(folder, 1, "e7e5")
    with pytest.raises(ValueError, match="already"):
        d.submit(folder, 1, "d7d5")
    assert d._reply_file(folder, 1).read_text().strip() == "e7e5"
    with pytest.raises(ValueError):
        d.store.write(folder / "match.json", json.dumps(dict(data, model="grok-test", cap=1)))
        d._load(folder)


def test_queued_move_survives_pause(folder):
    with pytest.raises(TimeoutError):
        d.read_turn(folder, timeout=0.001)
    (folder / "replies").mkdir()
    d.store.write(d._reply_file(folder, 1), "e7e5")
    d.store.write(d._reply_file(folder, 3), "invalid")
    with pytest.raises(ValueError):
        d.play(folder, 0)
    data, board = d._load(folder)
    assert board.ply() == 3 and data["state"] == "paused"
    d.store.write(d._reply_file(folder, 3), "d8h4")
    d.play(folder, 0)
    assert d._load(folder)[1].result() == "0-1"
