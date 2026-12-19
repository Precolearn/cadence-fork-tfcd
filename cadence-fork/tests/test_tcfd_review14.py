"""Offline scoring checks with synthetic records. No player or UCI process may start."""

import json
from types import SimpleNamespace

import pytest

chess = pytest.importorskip("chess")
r = pytest.importorskip("benchmarks.tcfd.review14")
arena = pytest.importorskip("benchmarks.tcfd.arena14")


@pytest.fixture(autouse=True)
def mock_referee(monkeypatch):
    started, visits = [], []

    def blocked(*args, **kwargs):
        pytest.fail("must not play a game or launch a chess engine")

    def fake_start(stack, executable):
        started.append(executable)
        return SimpleNamespace(id={"name": "Mock 14"})

    def score(referee, board, move, nodes):
        visits.append((board.ply(), move.uci(), nodes))
        alternate = next(m for m in board.legal_moves if m != move)
        loss = 150 if board.turn else 50
        return dict(
            ply=board.ply() + 1,
            side="white" if board.turn else "black",
            fen=board.fen(),
            san=board.san(move),
            uci=move.uci(),
            alternative=board.san(alternate),
            actual_cp=0,
            alternative_cp=loss,
            loss_cp=loss,
        )

    monkeypatch.setattr(arena, "_controller", blocked)
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", blocked)
    monkeypatch.setattr(r.judge12, "find_engine", lambda path: __file__)
    monkeypatch.setattr(r, "_engine", fake_start)
    monkeypatch.setattr(r.judge12, "_row", score)
    monkeypatch.setattr(
        arena, "OPENINGS", (("Test", "f2f3 e7e5"), ("Draw", "g1f3 g8f6"), ("Resign", "f2f3 e7e5"))
    )
    monkeypatch.setattr(r, "COUNT", 6)
    return started, visits


def _fixture(root, number, line="g2g4 d8h4", resign=False):
    folder = root / f"game{number}"
    folder.mkdir()
    data = dict(**arena._identity(number), created=0, moves=[], resignation=None)
    board = chess.Board()
    for action in arena.OPENINGS[(number - 1) // 2][1].split():
        arena._append(data, board, board.parse_uci(action), "opening", 0, 0)
    for i, action in enumerate(line.split()):
        actor = "tcfd" if arena._tcfd(data, board) else "agent"
        metadata = {}
        if actor == "tcfd":
            metadata = dict(
                cpu_s=0.25,
                leaves=6,
                hits=3,
                depth=3,
                search=dict(nodes=15, iterations=[[1, "a", 1, 0], [2, action, 0, 6]]),
            )
        arena._append(
            data,
            board,
            board.parse_uci(action),
            actor,
            arena._round(data, board),
            i + 1,
            seconds=0.5,
            **metadata,
        )
    if resign:
        data["resignation"] = {"uci": "resign"}
    arena._publish(root, data, board, "thinking")
    return folder


def test_partial_no_completed_and_strict_mode_never_launch(tmp_path, mock_referee):
    incomplete = _fixture(tmp_path, 1, "g2g4")
    report = r.review(tmp_path, partial=True)
    assert report["completed"] == 0 and report["summary"]["agent"]["score"] == [0, 0]
    assert report["summary"]["tcfd"]["cost"]["total"]["leaves"] is None
    with pytest.raises(ValueError, match="not complete"):
        r.review(tmp_path)
    assert not (incomplete / "judge.json").exists() and mock_referee == ([], [])


def test_cache_reuse_node_limit_and_preset_exclusion(tmp_path, mock_referee):
    starts, visits = mock_referee
    path = _fixture(tmp_path, 1)
    report = r.review(tmp_path, partial=True)
    assert not report["complete"] and report["completed"] == 1
    assert visits == [(2, "g2g4", 3000), (3, "d8h4", 3000)]
    assert report["paired"]["complete"] == 0
    assert report["pairs"][0]["tcfd_points"] is None
    assert report["summary"]["tcfd"]["cost"]["decisions"] == 1
    assert report["summary"]["tcfd"]["cost"]["per_success"]["cpu_s"] is None
    assert report["summary"]["agent"]["judge"]["counterfactual"] == [1, 1]
    assert report["summary"]["agent"]["cost"]["per_success"]["leaves"] is None
    saved = json.loads((path / "judge.json").read_bytes())
    assert saved["rows"][0]["loss_cp"] is None and len(saved["rows"]) == 4
    assert saved["summary"]["white"]["counterfactual"] == [0, 1]
    assert r.review(tmp_path, partial=True) == report
    assert len(starts) == 1 and len(visits) == 2
    r.review(tmp_path, partial=True, nodes=4000)
    assert len(starts) == 2 and visits[-1] == (3, "d8h4", 4000)


def test_complete_pairs_include_draw_and_resignation(tmp_path, mock_referee):
    starts, visits = mock_referee
    _fixture(tmp_path, 1)
    _fixture(tmp_path, 2)
    for n in (3, 4):
        _fixture(tmp_path, n, "f3g1 f6g8 g1f3 g8f6 f3g1")
    _fixture(tmp_path, 5, "g2g4", resign=True)
    _fixture(tmp_path, 6, "", resign=True)
    path = tmp_path / "review.json"
    args = ["--dir", str(tmp_path), "--out", str(path)]
    r.main(args)
    report = json.loads(path.read_bytes())
    assert report["complete"] and report["completed"] == 6
    assert report["paired"]["tcfd"] == dict(wins=1, draws=2, losses=0, score=[4, 6])
    assert report["paired"]["agent"] == dict(wins=0, draws=2, losses=1, score=[2, 6])
    assert report["summary"]["tcfd"]["win_rate"] == [3, 6]
    assert report["by_color"]["white"]["tcfd"]["score"] == [1.5, 3]
    assert report["by_color"]["black"]["tcfd"]["score"] == [2.5, 3]
    assert report["games"][5]["rows"] == []
    assert report["games"][4]["termination"] == "resignation"
    assert report["games"][1]["summary"]["tcfd"]["cost"]["per_success"]["cpu_s"] == 0.25
    assert report["games"][1]["summary"]["tcfd"]["cost"]["total"]["nodes"] == 15
    assert report["games"][1]["summary"]["tcfd"]["cost"]["changed"] == [1, 1]
    assert report["games"][0]["summary"]["tcfd"]["major"] == [1, 1]
    assert report["games"][1]["summary"]["agent"]["major"] == [1, 1]
    assert len(starts) == 1 and len(visits) == 15
    r.main(args)
    assert len(starts) == 1 and json.loads(path.read_bytes()) == report


def test_rejects_changed_cache_and_unmatched_receipt(tmp_path):
    folder = _fixture(tmp_path, 1)
    r.review(tmp_path, partial=True)
    file = folder / "judge.json"
    report = json.loads(file.read_bytes())
    report["rows"][2]["uci"] = "a1a2"
    file.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="damaged"):
        r.review(tmp_path, partial=True)
    (folder / "game.pgn").write_text("different game")
    with pytest.raises(ValueError, match="PGN"):
        r.review(tmp_path, partial=True)


def test_across_excludes_current_game_same_round_later_replies_and_other_role():
    def event(game, turn, role="tcfd", loss=150, uci="e2e4", drop=None):
        return dict(
            game=game,
            round=turn,
            ply=turn * 2 - 1,
            actor=role,
            fen=chess.Board().fen(),
            uci=uci,
            loss_cp=loss,
            counterfactual=loss <= 50,
            exposed=["P"],
            dropped=drop,
            reply_round=turn + 1,
        )

    a = event(1, 1, drop="P")
    b = event(3, 1, uci="c2c4")
    c = event(3, 2, uci="e2e4", drop="P")
    d = event(5, 3, loss=50, uci="d2d4")
    e = event(2, 3, role="agent")
    r._across([d, e, b, c, a])
    assert a["cross_memory"] is b["cross_memory"] is e["cross_memory"] is None
    assert c["errors"] == [[1, 1]] and c["repeat_major"] and not c["drop_opportunities"]
    assert d["cross_memory"] and not d["repeat_major"]
    assert d["drop_opportunities"] == {"P": [1, 1]}
    assert not e["drop_opportunities"]


def test_energy_pool_uses_actual_chronology_and_charges_every_decision():
    def point(t):
        key = "intel-rapl:0/package-0"
        return dict(
            monotonic_ns=t, energy_uj={key: t * 1_000_000}, max_energy_range_uj={key: 20_000_000}
        )

    def step(t):
        return dict(leaves=20, cpu_s=1, joules=2, meter={"start": point(t), "stop": point(t + 2)})

    costs = r._cost([step(4), step(1)], 1)
    assert costs["per_success"]["joules"] == 4 and costs["per_success"]["leaves"] == 40
    assert r._cost([step(1), step(2)], 1)["total"]["joules"] is None
    assert r._cost([step(1), {}], 1)["total"]["joules"] is None
    with pytest.raises(ValueError):
        r._cost([dict(step(1), joules=0)], 1)


@pytest.mark.parametrize("line", ["e2e4 d7d5 e4e5 f7f5", "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6"])
def test_exposure_matches_full_history_reference(line):
    board = chess.Board()
    for m in line.split():
        board.push_uci(m)
    assert r._exposure(board, board.is_repetition(2)) == r.compare13._drop_types(board, r.PIECES)
