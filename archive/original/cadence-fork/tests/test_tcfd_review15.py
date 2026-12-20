"""Synthetic tournament receipts. Do not run a player, real tournament or UCI process."""

import json
from types import SimpleNamespace

import pytest

chess = pytest.importorskip("chess")
r = pytest.importorskip("benchmarks.tcfd.review15")
arena = pytest.importorskip("benchmarks.tcfd.arena15")
meter = pytest.importorskip("benchmarks.tcfd.meter15")

DRAW = ("Draw", "g1f3 g8f6")
MATE = ("Mate", "f2f3 e7e5")


@pytest.fixture(autouse=True)
def referee(monkeypatch):
    visits = []

    def blocked(*args, **kwargs):
        pytest.fail("no controller or UCI engine may start in tests")

    def judge(ref, board, move, nodes):
        visits.append((board.ply(), nodes))
        return dict(
            ply=board.ply() + 1,
            side="white" if board.turn else "black",
            san=board.san(move),
            uci=move.uci(),
            fen=board.fen(),
            loss_cp=150 if board.turn else 50,
        )

    monkeypatch.setattr(arena, "OPENINGS", (DRAW, MATE, MATE, MATE, MATE))
    monkeypatch.setattr(arena, "EXTRAS", (MATE,) * 5 + (DRAW, MATE))
    monkeypatch.setattr(arena, "_controllers", blocked)
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", blocked)
    monkeypatch.setattr(r.judge12, "find_engine", lambda path: __file__)
    monkeypatch.setattr(r.review14, "_engine", lambda *a: SimpleNamespace(id={"name": "Mock"}))
    monkeypatch.setattr(r.judge12, "_row", judge)
    return visits


def _measures(tick):
    def point(t):
        cpu = "intel-rapl:0/package-0"
        dram = "intel-rapl:0:0/package-0"
        return dict(
            monotonic_ns=t * 1_000_000,
            cpu_uj={cpu: t * 1_000_000},
            cpu_max_uj={cpu: 10**12},
            dram_uj={dram: t * 100_000},
            dram_max_uj={dram: 10**12},
            gpu_uj={"gpu-a": t * 10_000},
        )

    start, stop = point(tick), point(tick + 1)
    energy = meter.interval(start, stop)
    return dict(meter={"start": start, "stop": stop}, energy=energy, joules=energy["cpu_joules"])


def _game(root, number, slot=None, attempt=0, parent=None, offset=0, finish=True):
    data, board = arena._new(
        root, number, slot or number, 0, attempt=attempt, parent=parent, offset=offset
    )
    if not finish:
        return
    seq = "f3g1 f6g8 g1f3 g8f6 f3g1" if data["opening"] == "Draw" else "g2g4 d8h4"
    for j, uci in enumerate(seq.split()):
        actor = "tcfd" if arena._tcfd(data, board) else "agent"
        metadata = {}
        stamp = number * 100 + j * 2
        if actor == "tcfd":
            search = dict(nodes=7, iterations=[[1, "a", 1, 0], [2, uci, 3, 4]])
            if data["tcfd_version"] == 15:
                search.update(reads=4, changed=1)
            metadata = dict(cpu_s=0.3, leaves=4, depth=2, hits=1, search=search, **_measures(stamp))
        arena._append(
            data,
            board,
            board.parse_uci(uci),
            actor,
            arena._round(data, board),
            stamp,
            seconds=1.0,
            **metadata,
        )
    arena._publish(root, data, board, "moved")


def test_partial_skips_live_games_and_reuses_checked_game_reviews(tmp_path, referee):
    _game(tmp_path, 5, finish=False)
    assert r.review(tmp_path, partial=True)["completed"] == 0
    with pytest.raises(ValueError, match="not complete"):
        r.review(tmp_path)
    _game(tmp_path, 6)
    report = r.review(tmp_path, partial=True)
    assert referee == [(2, 3000), (3, 3000)]
    assert not report["complete"] and report["regular_completed"] == 1
    assert report["versions"]["14"]["tcfd"]["score"] == [1, 1]
    assert report["versions"]["15"]["agent"]["win_rate"] == [0, 0]
    assert not (tmp_path / "game5" / "judge.json").exists()
    path = tmp_path / "game6" / "judge.json"
    old = json.loads(path.read_bytes())
    assert old["format"] == r.CACHE
    assert old["rows"][0]["loss_cp"] is None
    assert old["summary"]["black"]["counterfactual"] == [1, 1]
    assert r.review(tmp_path, partial=True) == report and len(referee) == 2
    r.review(tmp_path, partial=True, nodes=2000)
    assert referee[-1] == (3, 2000)
    (tmp_path / "game6" / "game.pgn").write_text("modified")
    with pytest.raises(ValueError, match="PGN"):
        r.review(tmp_path, partial=True)


def test_official_slots_playoffs_and_drawn_attempts_are_separate(tmp_path, referee):
    for n in range(1, 21):
        _game(tmp_path, n)
    arena._status(tmp_path, "over", 3)
    with pytest.raises(ValueError, match="undecided"):
        r.review(tmp_path)
    assert not referee
    for n in range(1, 5):
        _game(tmp_path, 20 + n, n, 1, n, 3)
    # Each controller now has a 5-5 split. Its playoff also ends in a draw.
    for n in (21, 22):
        _game(tmp_path, n + 4, n, offset=4)
        _game(tmp_path, n + 6, n, 1, n + 4, 7)
    arena._status(tmp_path, "over", 8)
    output = tmp_path / "review.json"
    args = ["--dir", str(tmp_path), "--out", str(output)]
    r.main(args)
    result = json.loads(output.read_bytes())
    assert result["complete"] and result["completed"] == 28
    assert result["regular_completed"] == 20 and result["paired"]["complete"] == 10
    for version in ("14", "15"):
        first = result["versions"][version]
        assert first["tcfd"]["win_rate"] == [4, 10]
        assert first["agent"]["repetition_draws"] == [2, 10]
        assert first["tcfd"]["score"] == [5, 10]
        assert result["paired"]["versions"][version]["complete"] == 5
        finals = result["official"][version]
        assert finals["regular_score"] == [5, 10] and finals["winner"] == "agent"
        assert finals["draw_attempts"] == 3 and len(finals["selected"]) == 11
        assert finals["tcfd"]["score"] == [5, 11] and finals["agent"]["score"] == [6, 11]
        assert result["tiebreak"][version]["tcfd"]["score"] == [1.5, 4]
        assert result["all_versions"][version]["agent"]["score"] == [7.5, 14]
    assert result["versions"]["14"]["tcfd"]["cost"]["reranked"] == [0, 0]
    assert result["versions"]["15"]["tcfd"]["cost"]["reranked"] == [13, 13]
    assert result["summary"]["agent"]["cost"]["per_success"]["cpu_s"] is None
    assert result["games"][5]["summary"]["tcfd"]["cost"]["per_success"] == {
        "leaves": 4,
        "nodes": 7,
        "joules": 1,
        "hits": 1,
        "cpu_s": 0.3,
        "seconds": 1.0,
        "cpu_joules": 1,
        "dram_joules": 0.1,
        "gpu_joules": 0.01,
    }
    assert len(referee) == 6 * 5 + 22 * 2
    r.main(args)
    assert result == json.loads(output.read_bytes())
    assert len(referee) == 6 * 5 + 22 * 2


def test_cross_history_isolated_even_for_same_actor_and_position(tmp_path):
    _game(tmp_path, 5)
    _game(tmp_path, 7)
    _game(tmp_path, 9)
    # The same position recurs on two later rounds, one per version.
    games = r._finished(tmp_path, True)
    records = []
    for n, (data, board) in games.items():
        for row in data["moves"][2:]:
            row["round"] = 1 if n == 5 else 2
        rows = r.review14._grade(data, board, None, 3000)
        r.judge12.summarize(rows)
        records.append((data, dict(rows=rows, pgn_sha256="mock", ledger_sha256="mock")))
    report = r._assemble(records, {}, False)
    assert report["versions"]["14"]["tcfd"]["across"]["repeat_major"] == [1, 1]
    assert report["versions"]["15"]["tcfd"]["across"]["repeat_major"] == [0, 0]


def test_per_domain_energy_missing_overlap_and_inconsistent_evidence():
    a, b = _measures(1), _measures(4)
    amounts, counts = r._energy([b, a])
    assert amounts == dict(cpu_joules=2, dram_joules=0.2, gpu_joules=0.02)
    assert counts["cpu_joules"] == 2
    b["meter"]["stop"]["gpu_uj"] = None
    b["energy"]["gpu_joules"] = None
    amounts, counts = r._energy([b, a])
    assert amounts["gpu_joules"] is None and counts["gpu_joules"] == 1
    assert amounts["cpu_joules"] == 2
    assert r._energy([a, a])[0]["cpu_joules"] is None
    with pytest.raises(ValueError, match="energy mismatch"):
        r._energy([dict(a, joules=0)])


def test_official_unresolved_tie_and_settled_version():
    contests = []
    for slot in range(1, 21):
        version = 14 if (slot - 1) % 4 < 2 else 15
        points = int(slot % 2 or slot == 4)
        contests.append(
            dict(
                id=slot,
                slot=slot,
                tcfd_version=version,
                points=dict(tcfd=points, agent=1 - points),
                termination="checkmate",
                result="1-0",
                rows=[],
                steps=[],
            )
        )
    official = r._official(contests)
    assert official["14"]["winner"] is None
    assert official["14"]["regular_score"] == [5, 10]
    assert official["15"]["winner"] == "tcfd"
    assert official["15"]["regular_score"] == [6, 10]
