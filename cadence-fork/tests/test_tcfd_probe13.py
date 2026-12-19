"""Strictly mocked policies and referee on legal miniature games."""

import json

import pytest

chess = pytest.importorskip("chess")
p = pytest.importorskip("benchmarks.tcfd.probe13")


def _row(board, move, loss):
    alternative = next(m for m in board.legal_moves if m != move)
    branches = dict(
        actual=dict(uci=move.uci(), cp=0, nodes=10),
        alternative=dict(uci=alternative.uci(), cp=loss, nodes=10),
        nomination=dict(uci=alternative.uci(), nodes=10),
    )
    return dict(
        ply=board.ply() + 1,
        side="white" if board.turn else "black",
        fen=board.fen(),
        uci=move.uci(),
        san=board.san(move),
        legal_count=board.legal_moves.count(),
        loss_cp=loss,
        alternative=board.san(alternative),
        actual_cp=0,
        alternative_cp=loss,
        branches=branches,
    )


def _archive(folder, start, line):
    folder.mkdir()
    board = chess.Board()
    rows, steps = [], []
    for uci in line.split():
        move = board.parse_uci(uci)
        loss = 150 if uci == "g2g4" else 149 if board.turn else 220
        rows.append(_row(board, move, loss))
        steps.append(dict(at=start + board.ply(), leaves=8))
        board.push(move)
    assert board.is_checkmate()
    return dict(
        steps=steps,
        rows=rows,
        protocol={"nodes_per_search": 10000},
        hashes={},
    )


@pytest.fixture
def records(tmp_path, monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("a mock test must never start an engine")

    monkeypatch.setattr(p.chess.engine.SimpleEngine, "popen_uci", blocked)
    games = {}
    for i, name in enumerate(["prior", "game1", "game2", "game3", "game4"]):
        folder = tmp_path / name
        games[name] = _archive(folder, i * 10, "f2f3 e7e5 g2g4 d8h4")
        if name in ("game2", "game3"):
            memfile = folder / "memory.json"
            memfile.write_text(json.dumps({"counts": [i]}))
            games[name]["hashes"]["memory.json"] = p.compare13._sha(memfile)

    def load(path, version, prior=False):
        assert prior == (path.name == "prior")
        assert version == ("13" if path.name in ("game2", "game3") else "12")
        return games[path.name]

    monkeypatch.setattr(p.compare13, "_load", load)

    class Original:
        def __init__(self, seed):
            assert seed == 21

        def choose(self, board):
            self.last = dict(move="g2g4", leaves=8)
            return board.parse_uci(self.last["move"])

    def init(self, seed, memory):
        assert seed == 21
        self.key = memory["counts"][0]

    def layer(self, game, origin):
        self.last["leaves"] += 7
        return [(0, game.parse_uci("f3f4"), None)]

    def choose(self, board):
        self.last = dict(hits=1, depth=4, leaves=0)
        self._layer(board, None)
        self._layer(board, None)
        self.last.update(move="d2d3" if self.key else "g2g4", shallow="f3f4")
        return board.parse_uci(self.last["move"])

    monkeypatch.setattr(p.chess12, "Player", Original)
    monkeypatch.setattr(p.strategy13.Player, "__init__", init)
    monkeypatch.setattr(p.strategy13.Player, "choose", choose)
    monkeypatch.setattr(p.strategy13.Player, "_layer", layer)

    calls = []

    def grade(referee, board, move, nodes):
        assert referee == "mock" and nodes == 10000
        calls.append((move.uci(), board.ply()))
        return _row(board, move, 50 if move.uci() == "d2d3" else 175)

    monkeypatch.setattr(p, "_engine", lambda *args: "mock")
    monkeypatch.setattr(p.judge12, "_row", grade)
    return games, calls


def test_replay_counterfactuals_and_deduplication(tmp_path, records):
    games, calls = records
    p.main(["--dir", str(tmp_path)])
    report = json.loads((tmp_path / "probe.json").read_text())
    assert calls == [("d2d3", 2), ("f3f4", 2)]
    assert report["work"] == dict(
        predictions=10, unique_candidates=3, new_ratings=2, engine_nodes=60
    )
    assert report["summary"]["game1_unseen"]["12"]["repeat"] == [0, 0]
    for name in ("prior", "game1"):
        scores = report["summary"][name]
        assert scores["12"]["repeat"] == scores["13_empty"]["repeat"] == [1, 1]
        assert scores["13_memory1"]["repaired"] == scores["13_memory2"]["repaired"] == [1, 1]
        assert scores["13_memory1"]["leaves"] == 14
        assert scores["13_memory1_shallow"]["leaves"] == 7
        assert scores["13_memory1_shallow"]["major"] == [1, 1]
        assert scores["13_memory1_shallow"]["repeat"] == [0, 1]
        assert len(report["rows"][name]) == 1
        assert report["rows"][name][0]["ply"] == 3
    with pytest.raises(SystemExit):
        p.main(["--dir", str(tmp_path)])


@pytest.mark.parametrize(
    ("prefix", "unseen"),
    [
        ("g1f3 g8f6 f3g1 f6g8 f2f3 e7e5", False),
        ("f2f3 e7e6", True),
    ],
)
def test_draw_history_kept_even_at_equivalent_positions(tmp_path, records, prefix, unseen):
    games, calls = records
    games["game1"] = _archive(tmp_path / "different", 10, prefix + " g2g4 d8h4")
    report = p.probe(tmp_path)
    assert len(calls) == 4
    assert report["summary"]["game1_unseen"]["12"]["repeat"] == [int(unseen), int(unseen)]


@pytest.mark.parametrize("invalid", ["unfinished", "snapshot", "mismatch", "chronology"])
def test_fail_before_any_engine_use(tmp_path, records, invalid):
    games, calls = records
    if invalid == "unfinished":
        del games["game4"]
    elif invalid == "snapshot":
        (tmp_path / "game2" / "memory.json").write_text("{}")
    elif invalid == "mismatch":
        games["prior"]["steps"][2]["leaves"] = 7
    else:
        games["game4"]["steps"][0]["at"] = 1
    with pytest.raises((ValueError, KeyError)):
        p.probe(tmp_path)
    assert not calls
