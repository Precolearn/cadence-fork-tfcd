"""Paired tournament receipts and restarts with a scripted local test controller."""

import io
import json

import pytest

chess = pytest.importorskip("chess")
a = pytest.importorskip("benchmarks.tcfd.arena14")


@pytest.fixture
def controller(monkeypatch):
    created = []

    class TestPlayer:
        def __init__(self):
            created.append(self)
            self.last = {}

        def choose(self, board):
            self.last = dict(depth=3, leaves=12, hits=2)
            return next(iter(board.legal_moves))

    monkeypatch.setattr(a, "_controller", TestPlayer)
    monkeypatch.setattr(a.store.grok12, "_exchange", lambda *a: pytest.fail("network"))
    return created


def at_batch(monkeypatch, root, callback):
    """Drive the public CLI synchronously at a waiting boundary, no live agent."""

    publish = a._status

    def status(folder, state, turn, pending=()):
        publish(folder, state, turn, pending)
        if state == "waiting":
            callback(turn, pending)

    monkeypatch.setattr(a, "_status", status)
    a.play(root)


def resign(ids):
    return " ".join(f"{i}=resign" for i in ids)


def move(root, i):
    _, board = a.load(root / f"game{i}")
    return f"{i}={next(iter(board.legal_moves)).uci()}"


def test_openings_and_two_batched_rounds(tmp_path, controller, monkeypatch, capsys):
    argv = ["--dir", str(tmp_path)]
    assert a.main([*argv, "--prepare"]) == 0
    positions = []
    for i in range(1, 21):
        d, b = a.load(tmp_path / f"game{i}")
        assert 4 <= b.ply() == d["opening_plies"] <= 6
        assert d["white" if i % 2 else "black"] == a.TCFD
        assert all(m["actor"] == "opening" and m["seconds"] is None for m in d["moves"])
        positions.append(b.fen())
    assert positions[::2] == positions[1::2] and len(set(positions)) == 10

    def act(turn, ids):
        assert turn in (1, 2) and list(ids) == list(range(1, 21))
        capsys.readouterr()
        a.read_turn(tmp_path, timeout=1)
        output = capsys.readouterr().out
        assert len(output.splitlines()) == 21
        assert output.startswith(f"Round {turn}\n")
        assert "leaves" not in output and "score" not in output
        args = [*argv, "--round", str(turn), "--reply"]
        replies = " ".join(move(tmp_path, i) for i in ids) if turn == 1 else resign(ids)
        assert a.main([*args, replies]) == 0
        assert "Round" not in capsys.readouterr().out

    at_batch(monkeypatch, tmp_path, act)
    assert len(controller) == 1
    assert a.verify(tmp_path) == ["1-0", "0-1"] * 10
    assert len(controller) == 2
    for i in (1, 2):
        folder = tmp_path / f"game{i}"
        d, b = a.load(folder)
        assert d["state"] == "over" and d["termination"] == "resignation"
        game = chess.pgn.read_game(io.StringIO((folder / "game.pgn").read_text(encoding="utf-8")))
        assert game.headers["Result"] == d["result"] and game.end().board() == b
        assert d["resignation"]["round"] == 2
        for row in d["moves"]:
            if row["actor"] == "tcfd":
                assert row["meter"]["stop"]["monotonic_ns"] >= row["meter"]["start"]["monotonic_ns"]
                assert row["cpu_s"] >= 0 and row["seconds"] >= 0
                assert row["depth"] == 3 and row["hits"] == 2
            else:
                assert all(row[k] is None for k in a.MEASURES)


def test_partial_invalid_stale_and_restart(tmp_path, controller, monkeypatch, capsys):
    monkeypatch.setattr(a, "IDS", range(1, 3))
    a.prepare(tmp_path)

    def first(turn, ids):
        assert ids == [1, 2]
        assert not a.submit(tmp_path, 1, "1=0000 2=resign 20=resign")
        assert "1 legal:" in capsys.readouterr().out
        assert not a.submit(tmp_path, 1, "2=e2e4")
        assert a._batch(tmp_path) == ("waiting", 1, [1])
        assert not a._receipt(tmp_path, 1, 1).exists()
        assert a._read(a._receipt(tmp_path, 2, 1))["uci"] == "resign"
        with pytest.raises(ValueError, match="stale"):
            a.submit(tmp_path, 2, "1=resign")
        raise KeyboardInterrupt

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        at_batch(m, tmp_path, first)
    assert a._batch(tmp_path)[0] == "paused"
    assert a.load(tmp_path / "game1")[0]["state"] == "waiting"
    assert a.load(tmp_path / "game2")[0]["resignation"] is None

    def resume(turn, ids):
        assert turn == 1 and ids == [1]
        assert a.submit(tmp_path, 1, "1=resign")

    at_batch(monkeypatch, tmp_path, resume)
    assert a.verify(tmp_path) == ["1-0", "0-1"]
    with pytest.raises(ValueError):
        a.submit(tmp_path, 1, "1=e7e5")
    assert len(controller) == 3
    a.play(tmp_path)
    assert len(controller) == 3


def test_checkmate_is_adjudicated_without_resignation(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "IDS", range(1, 3))
    monkeypatch.setattr(a, "OPENINGS", (("test", "e2e3 e7e5 f1c4 b8c6 d1h5 g8f6"),))

    class Mate:
        def choose(self, board):
            self.last = dict(depth=1, hits=0, leaves=0)
            return board.parse_uci("h5f7")

    monkeypatch.setattr(a, "_controller", Mate)
    a.prepare(tmp_path)

    def answer(turn, ids):
        assert turn == 1 and ids == [2]
        assert a.submit(tmp_path, 1, "2=h5f7")

    at_batch(monkeypatch, tmp_path, answer)
    assert a.verify(tmp_path) == ["1-0", "1-0"]
    for n in a.IDS:
        d, b = a.load(tmp_path / f"game{n}")
        assert b.is_checkmate() and d["termination"] == "checkmate"


def test_detect_receipt_replay_search_and_pgn_tampering(tmp_path, controller, monkeypatch):
    monkeypatch.setattr(a, "IDS", range(1, 2))
    a.prepare(tmp_path)
    with pytest.raises(ValueError):
        a.prepare(tmp_path)
    with pytest.raises(ValueError):
        a.verify(tmp_path)
    at_batch(monkeypatch, tmp_path, lambda turn, ids: a.submit(tmp_path, turn, resign(ids)))
    assert a.verify(tmp_path) == ["1-0"]
    game = tmp_path / "game1"
    receipt = a._receipt(tmp_path, 1, 1)
    ledger = game / "match.json"
    data = a._read(ledger)
    data["moves"][-1]["leaves"] += 1
    for path, bad in [
        (receipt, json.dumps(dict(a._read(receipt), fen="wrong"))),
        (ledger, json.dumps(data)),
        (game / "game.pgn", "bad"),
    ]:
        old = path.read_bytes()
        path.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            a.verify(tmp_path)
        path.write_bytes(old)
    a._receipt(tmp_path, 1, 2).write_text("{}")
    with pytest.raises(ValueError, match="extra"):
        a.verify(tmp_path)
