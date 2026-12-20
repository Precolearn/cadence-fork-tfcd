"""Synthetic scores on legal moves, no network, search engines, or live folders."""

import json

import pytest

chess = pytest.importorskip("chess")
c = pytest.importorskip("benchmarks.tcfd.compare13")


def _game(name, line, losses):
    board = chess.Board()
    rows = []
    for action, loss in zip(line.split(), losses, strict=True):
        move = board.parse_uci(action)
        alt = next(m for m in board.legal_moves if m != move)
        row = dict(
            ply=board.ply() + 1,
            side="white" if board.turn else "black",
            fen=board.fen(),
            uci=move.uci(),
            san=board.san(move),
            legal_count=board.legal_moves.count(),
            loss_cp=loss,
            actual_cp=0,
            alternative_cp=loss,
            alternative=board.san(alt),
            branches=dict(
                actual=dict(uci=action, cp=0),
                alternative=dict(uci=alt.uci(), cp=loss),
                nomination=dict(uci=alt.uci()),
            ),
        )
        rows.append(row)
        board.push(move)
    return dict(id=name, plies=len(rows), rows=rows), board


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def _archive(folder, game_no, version):
    folder.mkdir()
    white = f"TCFD {version}"
    game, board = _game(folder.name, "f2f3 e7e5 g2g4 d8h4", [50, 0, 150, 0])
    (folder / "game.pgn").write_text(c.chess12.pgn(board, white, c.arena12.AGENT))
    match = dict(
        state="over", version=1, model=None, opponent="agent", cap=0, requests=[], moves=[]
    )
    if game_no:
        match.update(white=white, memory_sha256=None)
    if version == "13":
        _write(folder / "memory.json", {})
        match["memory_sha256"] = c._sha(folder / "memory.json")
    for i, row in enumerate(game["rows"]):
        step = dict(uci=row["uci"], at=game_no * 10 + i, seconds=1)
        if game_no and row["side"] == "white":
            step.update(leaves=3 + i, depth=2, cpu_s=0.25, hits=1, joules=None)
        match["moves"].append(step)
    _write(folder / "match.json", match)
    report = dict(
        format="tcfd12-chess-review-v1",
        players=dict(white=white, black=c.arena12.AGENT),
        result="0-1",
        pgn_sha256=c._sha(folder / "game.pgn"),
        seed=21,
        engine="fixture",
        engine_sha256="a" * 64,
        chess="1.11.2",
        nodes_per_search=10000,
        threads=1,
        hash_mib=16,
        rows=game["rows"],
        summary=c.judge12.summarize(game["rows"]),
        definitions=c.judge12.DEFINITIONS,
    )
    _write(folder / "judge.json", report)


@pytest.fixture
def series(tmp_path):
    _archive(tmp_path / "prior", 0, "12")
    for i, version in enumerate(c.ORDER, 1):
        _archive(tmp_path / f"game{i}", i, version)
    return tmp_path


def test_closed_abba_uses_only_completed_same_version_games_and_all_costs(series):
    out = series / "comparison.json"
    args = ["--dir", str(series), "--out", str(out)]
    c.main(args)
    data = json.loads(out.read_text())
    assert data == c.compare(series)
    assert [g["references"] for g in data["games"]] == [
        ["prior"],
        ["prior"],
        ["prior", "game2"],
        ["prior", "game1"],
    ]
    for version in data["versions"].values():
        assert version["win_rate"] == [0, 2] and version["losses"] == 2
        assert version["judge"]["black"]["counterfactual"] == [4, 4]
        assert version["judge"]["white"]["planning"] == [0, 0]
        assert version["judge"]["white"]["memory"] == [0, 0]
        assert version["across"]["white"]["memory"] == [2, 4]
        assert version["across"]["white"]["repeat_major"] == [2, 2]
        assert version["across"]["black"]["repeat_major"] == [0, 0]
        assert version["cost"]["successes"] == 2
        assert version["cost"]["decisions"] == 4
        assert version["cost"]["per_success"] == {
            "leaves": 8,
            "cpu_s": 0.5,
            "hits": 2,
            "seconds": 2,
            "joules": None,
        }
    with pytest.raises(SystemExit):
        c.main(args)
    assert data == json.loads(out.read_text())


@pytest.mark.parametrize(
    ("file", "path", "bad"),
    [
        ("judge", ["pgn_sha256"], "a" * 64),
        ("judge", ["engine_sha256"], "b" * 64),
        ("judge", ["nodes_per_search"], 2000),
        ("judge", ["summary", "black", "memory"], [1, 1]),
        ("judge", ["rows", 0, "side"], "black"),
        ("judge", ["rows", 0, "branches", "actual", "cp"], 500),
        ("judge", ["rows", 0, "loss_cp"], 500),
        ("match", ["white"], "TCFD 12"),
        ("match", ["moves", 0, "at"], 1),
        ("match", ["moves", 0, "cpu_s"], -1),
        ("match", ["moves", 0, "joules"], 2),
        ("match", ["moves", 0, "uci"], "f2f4"),
        ("match", ["state"], "paused"),
        ("match", ["memory_sha256"], None),
    ],
)
def test_disagreements_and_tampering_are_rejected(series, file, path, bad):
    record = series / "game2" / f"{file}.json"
    obj = json.loads(record.read_text())
    branch = obj
    for key in path[:-1]:
        branch = branch[key]
    branch[path[-1]] = bad
    _write(record, obj)
    with pytest.raises(ValueError):
        c.compare(series)


def test_piece_exposure_separates_exact_repeat_and_current_severity():
    line = "e2e3 d7d5 d1h5 g8f6 h5f7 e8f7"
    old, _ = _game("prior", line, [0, 0, 0, 0, 150, 0])
    current, _ = _game("game1", line, [0, 0, 0, 0, 149, 0])
    result = c._across(current, [old], "white")
    assert result["repeat_major"] == [1, 1] and result["still_major"] == 0
    assert result["repeat_drop"][0] == 0
    current["rows"][4]["loss_cp"] = 150
    result = c._across(current, [old], "white")
    assert result["repeat_drop"][0] == 1 and result["still_major"] == 1
    assert next(e for e in result["drops"] if e["repeated"])["piece"] == "Q"
    assert c._across(current, [], "white")["repeat_drop"] == [0, 0]
    assert c._across(current, [old], "black")["repeat_drop"] == [0, 0]


def test_same_game_does_not_count_as_prior_and_correction_must_change_move():
    history, _ = _game("prior", "g1f3 g8f6 f3g1 f6g8", [150, 0, 0, 0])
    current, _ = _game("game1", "g1f3 g8f6 f3g1 f6g8 e2e3", [0] * 5)
    assert c._across(current, [], "white")["memory"] == [0, 0]
    result = c._across(current, [history], "white")
    assert result["repeat_major"] == [1, 2]
    assert result["memory"] == [2, 3]
    assert all(e["previous"]["game"] == "prior" for e in result["exact"])


def test_pool_censors_zero_success_missing_energy_and_time_overlap():
    def point(t):
        key = "intel-rapl:0/package-0"
        return dict(
            monotonic_ns=t, energy_uj={key: t * 1_000_000}, max_energy_range_uj={key: 20_000_000}
        )

    def step(t):
        return dict(
            leaves=1,
            hits=0,
            depth=2,
            seconds=1,
            cpu_s=0.5,
            joules=2,
            meter=dict(start=point(t), stop=point(t + 2)),
        )

    s1, s2 = step(1), step(4)
    assert c._cost([s1, s2], 1)["per_success"]["joules"] == 4
    assert c._cost([s2, s1], 1)["total"]["joules"] is None
    missing = dict(s2, meter=None, joules=None)
    assert c._cost([s1, missing], 1)["total"]["joules"] is None
    costs = c._cost([s1], 0)
    assert costs["total"]["leaves"] == 1
    assert all(v is None for v in costs["per_success"].values())


def test_search_change_and_memory_hits_are_distinct():
    common = dict(uci="e2e4", leaves=100, seconds=1, cpu_s=0.2, joules=None)
    first = dict(**common, hits=0, depth=2, search=dict(move="e2e4", leaves=100))
    second = dict(
        **common,
        hits=23,
        depth=4,
        search=dict(move="e2e4", leaves=100, depth=4, hits=23, shallow="e2e3", changed=True),
    )
    c._measurement(first)
    c._measurement(second)
    costs = c._cost([first, second], 1)
    assert costs["depth_counts"] == {"2": 1, "4": 1}
    assert costs["decisions_with_hits"] == 1
    assert costs["changed"] == [1, 1]
    second["search"]["changed"] = False
    with pytest.raises(ValueError):
        c._measurement(second)
