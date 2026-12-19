"""Synthetic positions, fake players and fake referee. Never inspect a live match."""

import itertools
import json
from types import SimpleNamespace

import pytest

chess = pytest.importorskip("chess")
t = pytest.importorskip("benchmarks.tcfd.transfer16")


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("real chess engines and players are forbidden in these tests")

    t._players.cache_clear()
    for mod in (t.strategy14, t.strategy15, t.strategy16):
        monkeypatch.setattr(mod, "Player", blocked)
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", blocked)
    monkeypatch.setattr(t.judge12, "find_engine", blocked)
    stamps = itertools.count(1)

    def sample():
        n = next(stamps)
        key = "intel-rapl:0/package-0"
        return dict(monotonic_ns=n, cpu_uj={key: n * 1_000_000}, cpu_max_uj={key: 10**12})

    monkeypatch.setattr(t.meter15, "sample", sample)


@pytest.fixture
def arena(tmp_path, monkeypatch):
    root = tmp_path / "arena"
    (root / "model").mkdir(parents=True)
    (root / "model/path.npz").write_bytes(b"model")
    (root / "model/risk.npz").write_bytes(b"risk")
    monkeypatch.setattr(t.arena16, "OPENINGS", (("Mock", "f2f3 e7e5"), ("Other", "d2d4 d7d5")))
    monkeypatch.setattr(t, "GAMES", range(1, 3))
    monkeypatch.setattr(t.arena16, "IDS", t.GAMES)
    monkeypatch.setattr(t, "ROUNDS", (1, 2))
    t.arena16._status(root, "waiting", 1)
    return root


def _save(root, number, finish=True):
    a = t.arena16
    data, board = a._new(root, number, number, 0)
    for uci in ("g2g4", "d8h4") if finish else ("g2g4",):
        actor = "tcfd" if a._tcfd(data, board) else "agent"
        a._append(data, board, board.parse_uci(uci), actor, 1, 1, seconds=2)
    a._publish(root, data, board, "moved")
    return root / f"game{number}"


class Fake:
    def __init__(self, limit, calls):
        self.limit, self.calls = limit, calls

    def choose(self, board):
        self.calls.append((tuple(m.uci() for m in board.move_stack), self.limit))
        move = list(board.legal_moves)[0]
        self.last = dict(move=move.uci(), leaves=self.limit, hits=0, depth=2, nodes=self.limit + 1)
        board.push(move)  # other arms and later positions must be isolated
        return move


@pytest.fixture
def calls(monkeypatch):
    records = []
    monkeypatch.setattr(t.strategy14, "Player", lambda budget=3239: Fake(budget, records))

    def player(model):
        assert (model / "path.npz").is_file()
        return Fake(1619, records)

    monkeypatch.setattr(t.strategy15, "Player", player)
    monkeypatch.setattr(t.strategy16, "Player", player)
    return records


def test_incremental_prediction_reads_only_committed_decisions(arena, calls, tmp_path):
    first = _save(arena, 1, finish=False)
    second = _save(arena, 2, finish=False)
    (second / "game.pgn").write_text("not a PGN")
    (arena / "game31").mkdir()
    (arena / "game31" / "match.json").write_text("not read: rematch")
    (second / "judge.json").write_text("not JSON")
    out = tmp_path / "transfer.json"
    args = ["--dir", str(arena), "--out", str(out), "--predict"]
    t.main(args)
    t.main(args)
    assert not out.exists()
    assert not (first / "judge.json").exists()
    assert all(prefix == ("f2f3", "e7e5") for prefix, _ in calls)
    assert sorted(limit for _, limit in calls) == [1619, 1619, 3239]
    directory = out.with_suffix(".predictions")
    cache = directory / "game2-r1.json"
    snap = json.loads(cache.read_bytes())
    assert list(sorted(snap["choices"])) == ["14", "15", "16"]
    assert snap["choices"]["15"]["budget"] == 1619
    assert snap["choices"]["14"]["energy"]["cpu_joules"] == 1
    data, board = t.arena16.load(first)
    t.arena16._append(data, board, board.parse_uci("d8h4"), "agent", 1, 2)
    t.arena16._publish(arena, data, board, "moved")
    assert t.predict(arena, directory) == dict(eligible=2, forced=0, reused=1)
    assert len(calls) == 6 and calls[-1][0] == ("f2f3", "e7e5", "g2g4")
    assert json.loads(cache.read_bytes()) == snap
    for file in ("risk.npz", "path.npz"):
        (arena / "model" / file).write_bytes(b"new weights")
        assert t.predict(arena, directory)["reused"] == 0
    assert len(calls) == 18
    sources = t._identity(arena / "model")["sources"]
    assert {"strategy16.py", "budget16.py", "arena16.py"} <= sources.keys()


def test_corrupted_or_over_budget_cache_is_rejected(arena, tmp_path, calls):
    _save(arena, 1)
    directory = tmp_path / "predictions"
    t.predict(arena, directory)
    cache = directory / "game1-r1.json"
    snap = json.loads(cache.read_bytes())
    snap["choices"]["16"]["leaves"] = 1620
    cache.write_text(json.dumps(snap))
    with pytest.raises(ValueError, match="damaged"):
        t.predict(arena, directory)
    del snap["checksum"]
    snap["checksum"] = t.review14._digest(snap)
    cache.write_text(json.dumps(snap))
    with pytest.raises(ValueError, match="cap exceeded"):
        t.predict(arena, directory)
    assert len(calls) == 3


def test_cannot_score_unfinished_regular_games_or_touch_arena(arena, tmp_path):
    _save(arena, 1)
    _save(arena, 2, finish=False)
    with pytest.raises(ValueError, match="not finished"):
        t.evaluate(arena, tmp_path / "predictions")
    t.arena16._status(arena, "over", 1)
    with pytest.raises(ValueError, match="invalid completed game"):
        t.evaluate(arena, tmp_path / "predictions")
    assert not (tmp_path / "predictions").exists()
    with pytest.raises(ValueError, match="outside"):
        t.predict(arena, arena / "predictions")
    assert not (arena / "predictions").exists()


def _judge(board, move, loss):
    other = next(m for m in board.legal_moves if m != move)
    branches = dict(
        actual=dict(uci=move.uci(), cp=0, nodes=12),
        nomination=dict(uci=other.uci(), cp=loss, nodes=12),
        alternative=dict(uci=other.uci(), cp=loss, nodes=12),
    )
    return dict(
        ply=board.ply() + 1,
        side="white" if board.turn else "black",
        fen=board.fen(),
        uci=move.uci(),
        san=board.san(move),
        legal_count=board.legal_moves.count(),
        alternative=board.san(other),
        actual_cp=0,
        alternative_cp=loss,
        loss_cp=loss,
        branches=branches,
    )


def test_final_freeze_judges_each_unique_candidate_once(arena, tmp_path, calls, monkeypatch):
    _save(arena, 1)
    _save(arena, 2)
    t.arena16._status(arena, "over", 1)

    def engine(path):
        assert len(calls) == 6
        return __file__

    evaluated = []

    def rate(referee, board, move, nodes):
        assert nodes == 3000
        evaluated.append((board.fen(), move.uci()))
        return _judge(board, move, 150 if move.uci() == "g2g4" else 50)

    monkeypatch.setattr(t.judge12, "find_engine", engine)
    monkeypatch.setattr(t.review14, "_engine", lambda *a: SimpleNamespace(id={"name": "mock"}))
    monkeypatch.setattr(t.judge12, "_row", rate)
    out = tmp_path / "results.json"
    args = ["--dir", str(arena), "--out", str(out)]
    t.main(args)
    result = json.loads(out.read_bytes())
    assert result["work"]["eligible"] == 2 and result["work"]["unavailable"] == 0
    assert result["sample"]["work"]["eligible"] == 2
    assert result["sample"]["work"]["unavailable"] == 2
    assert result["sample"]["summary"] == result["summary"]
    assert result["paired"]["target"] == "16 - 14"
    assert result["sample"]["paired"] == result["paired"]
    assert result["work"]["engine_nodes"] == 4 * 36
    assert len(set(evaluated)) == len(evaluated) == 4
    assert result["paired"]["ci95"] == [0, 0]
    stats = result["summary"]
    assert stats["14"]["success"] == [2, 2]
    assert stats["14"]["leaves_per_success"] == 3239
    assert stats["16"]["leaves_per_success"] == stats["15"]["leaves_per_success"] == 1619
    assert stats["15"]["cost"]["total"]["cpu_joules"] == 2
    assert stats["16"]["cost"]["total"]["cpu_joules"] == 2
    assert stats["15"]["cost"]["per_success"]["dram_joules"] is None
    assert stats["agent"]["success"] == [1, 2] and stats["agent"]["major"] == [1, 2]
    assert stats["agent"]["cost"]["per_success"]["seconds"] == 4
    assert stats["agent"]["cpu_s"] is None
    assert result["sample"]["by_round"]["2"]["15"]["cpu_s_per_success"] is None
    assert result["by_color"]["white"]["agent"]["major"] == [1, 1]
    with pytest.raises(SystemExit):
        t.main(args)


def test_only_selected_local_turns_and_no_forced_replay(tmp_path):
    assert t.ROUNDS == (6, 12, 18, 24)
    data = dict(id=1, phase="regular", opening="A", moves=[])
    board = chess.Board()
    # Black must answer Qh5+ with g6. The forced decision still advances the local clock.
    for uci in (
        "e2e4",
        "f7f6",
        "d1h5",
        "g7g6",
        "f1c4",
        "b8c6",
        "d2d3",
        "e7e5",
        "b1c3",
        "b7b6",
        "g1f3",
        "c8b7",
        "c1e3",
        "d7d6",
    ):
        i = board.ply()
        data["moves"].append(
            dict(
                actor="opening" if i < 3 else ("tcfd" if board.turn else "agent"),
                round=90 + i,
                uci=uci,
            )
        )
        board.push_uci(uci)
    assert [(turn, step["round"], b.ply()) for turn, step, b in t._cases(data, board, True)] == [
        (6, 103, 13)
    ]
    assert len(list(t._cases(data, board))) == 6
    while board.ply() > 4:
        board.pop()
        data["moves"].pop()
    (tmp_path / "path.npz").write_bytes(b"model")
    (tmp_path / "risk.npz").write_bytes(b"risk")
    frozen = t._collect(
        {1: (data, board)}, tmp_path, tmp_path, t._identity(tmp_path), 1, None, False
    )
    assert frozen["forced"] == [[1, 1]] and not frozen["rows"]


def _case(game, a, b):
    return dict(
        game=game,
        opening="A" if game == 1 else "B",
        choices={
            key: dict(success=(a if key == "14" else b), major=False, leaves=10, cpu_s=0.5)
            for key in t.POLICIES
        },
    )


def test_bootstrap_draws_whole_paired_games_and_weights_each_decision(monkeypatch):
    rows = [_case(1, False, True)] * 4 + [_case(2, True, False)]
    stats = t._bootstrap(rows)
    assert stats == t._bootstrap(rows[::-1])
    assert stats["delta"] == 0.6 and stats["clusters"] == 2
    assert stats["rates"]["16"]["value"] == 0.8
    monkeypatch.setattr(t.arena16, "OPENINGS", (("A", ""), ("B", "")))
    without = t._paired(rows)["leave_one_opening_out"]
    assert without["A"]["delta"] == -1 and without["A"]["decisions"] == 1
    assert without["B"]["delta"] == 1 and without["B"]["decisions"] == 4
    assert stats["ci95"] == [-1, 1]
    assert stats["lower95"] == -1 and stats["noninferior"] is False
    same = [_case(n, bool(n % 2), bool(n % 2)) for n in range(20)]
    assert t._bootstrap(same)["ci95"] == [0, 0]
    assert t._bootstrap(same)["noninferior"] is True


def test_margin_is_strict_and_no_inference_from_one_game():
    rows = [_case(i, True, j > 0) for i in range(2) for j in range(20)]
    stats = t._bootstrap(rows)
    assert stats["lower95"] == stats["delta"] == -0.05
    assert stats["noninferior"] is False
    for sparse in ([], rows[:20]):
        assert t._bootstrap(sparse)["noninferior"] is None
        assert t._bootstrap(sparse)["ci95"] is None


def test_failed_decisions_count_towards_cost():
    stats = t._summary([_case(1, False, False), _case(2, True, False)])
    assert stats["14"]["cpu_s_per_success"] == 1
    assert stats["14"]["leaves_per_success"] == 20
    assert stats["16"]["cpu_s"] == 1
    assert stats["15"]["cpu_s_per_success"] is None


def test_follow_tracks_only_changed_regular_games(arena, calls, tmp_path, monkeypatch):
    first = _save(arena, 1, finish=False)
    _save(arena, 2)
    sleeps = []

    def update(seconds):
        sleeps.append(seconds)
        assert len(sleeps) <= 2
        if len(sleeps) == 2:
            data, board = t.arena16.load(first)
            t.arena16._append(data, board, board.parse_uci("d8h4"), "agent", 1, 2)
            t.arena16._publish(arena, data, board, "over")

    monkeypatch.setattr(t.time, "sleep", update)
    directory = tmp_path / "predictions"
    result = t.predict(arena, directory, follow=True)
    assert sleeps == [10, 10]
    assert len(calls) == 6
    assert result == {"eligible": 2, "forced": 0, "reused": 0}
    assert t.predict(arena, directory, follow=True)["reused"] == 2
    assert len(calls) == 6


def test_prepass_and_all_share_measurements(arena, calls, tmp_path, monkeypatch):
    monkeypatch.setattr(t, "ROUNDS", (2,))
    a = t.arena16
    data, board = a._new(arena, 2, 2, 0)
    for i, uci in enumerate(("a2a3", "a7a6", "g2g4", "d8h4")):
        actor = "tcfd" if a._tcfd(data, board) else "agent"
        a._append(data, board, board.parse_uci(uci), actor, 1 + i // 2, i, seconds=1)
    a._publish(arena, data, board, "over")
    directory = tmp_path / "cache"
    assert t.predict(arena, directory, sample_only=True)["eligible"] == 1
    snap = (directory / "game2-r2.json").read_bytes()
    assert not (directory / "game2-r1.json").exists()
    assert len(calls) == 3
    assert t.predict(arena, directory) == {"eligible": 2, "forced": 0, "reused": 1}
    assert (directory / "game2-r2.json").read_bytes() == snap
    assert len(calls) == 6
    # Use the actual process pool only with a warm cache of synthetic moves.
    assert t.predict(arena, directory, jobs=2)["reused"] == 2
    assert len(calls) == 6


def test_parallel_measurements_do_not_attribute_joules(arena, calls, tmp_path, monkeypatch):
    from contextlib import nullcontext

    monkeypatch.setattr(
        t, "ProcessPoolExecutor", lambda **kw: nullcontext(SimpleNamespace(map=map))
    )
    _save(arena, 1)
    directory = tmp_path / "predictions"
    t.predict(arena, directory, jobs=2)
    snap = json.loads((directory / "game1-r1.json").read_bytes())
    item = snap["choices"]["16"]
    assert item["workers"] == 2 and item["joules"] == 1
    row = _case(1, True, True)
    row["choices"]["16"].update(item)
    cost = t._summary([row])["16"]["cost"]
    assert cost["parallel"] and cost["coverage"]["cpu_joules"] == 1
    assert cost["per_success"]["cpu_joules"] is None
    assert cost["per_success"]["cpu_s"] == item["cpu_s"]
    assert t.predict(arena, directory, jobs=1)["reused"] == 1
    assert len(calls) == 3


def test_illegal_cli_combinations(arena, tmp_path):
    args = ["--dir", str(arena), "--out", str(tmp_path / "report.json")]
    for extra in (["--follow"], ["--sample-only"], ["--predict", "--jobs", "0"]):
        with pytest.raises(SystemExit):
            t.main(args + extra)
