"""Training, inference, adaptive allocation and controls on synthetic traces."""

import json
from pathlib import Path

import numpy as np
import pytest

chess = pytest.importorskip("chess")


@pytest.fixture
def lib(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import ablate16, budget16, learn16, strategy16

    return strategy16, budget16, learn16, ablate16


@pytest.fixture
def model(tmp_path, lib):
    from benchmarks.tcfd import learn15

    _, b, learner, _ = lib
    board = chess.Board()
    path = []
    for u in ["d2d4", "d7d5", "b1c3", "g8f6"]:
        path.append((board.fen(), u))
        board.push_uci(u)
    learn15.fit([("won", path)], set(), tmp_path, 1)
    rows = []
    for k in range(10):
        for changed in [True, False]:
            t = [[1, 0, k / 10, 16], [2, int(changed), 0.4, 45]]
            rows.append(dict(x=b.signals(t, 8, 100), unstable=changed, failed=False))
    stats = learner.fit(rows, tmp_path)
    assert stats["samples"] == 20 and stats["per_class"] == 10
    return tmp_path


def test_trace_independent_of_action_names(lib):
    _, budget, _, _ = lib
    args = (32, 1619)
    a = [[1, "A", 0.4, 45], [2, "B", 0.1, 500]]
    b = [[1, 20, 0.4, 45], [2, 80, 0.1, 500]]
    np.testing.assert_array_equal(budget.signals(a, *args), budget.signals(b, *args))
    b[1][1] = 20
    assert budget.signals(a, *args) != budget.signals(b, *args)


@pytest.mark.parametrize("width", [1, 3, 12, 34, 70])
def test_monotone_breadth(lib, width):
    f = lib[1].Allocator.breadth
    risks = [f(width, 1100, 500, r) for r in [0, 0.2, 0.5, 0.9, 1]]
    assert risks == sorted(risks)
    assert 1 <= min(risks) <= max(risks) <= width
    if width > 5:
        assert risks[0] < risks[-1]
        assert f(width, 0, 500, 1) < risks[-1]


def test_learn_rejects_missing_class(lib, tmp_path):
    with pytest.raises(ValueError, match="both"):
        lib[2].fit([dict(x=[1.0], unstable=False, failed=False)], tmp_path)


def test_trajectory_labels_follow_archive(lib, tmp_path):
    folder = tmp_path / "arena/game1"
    folder.mkdir(parents=True)
    action = dict(uci="b1c3", search=dict(iterations=[[1, "d2d4", 30, 20], [2, "b1c3", 55, 80]]))
    (folder / "match.json").write_text(json.dumps(dict(moves=[action])))
    row = dict(actor="tcfd", ply=1, uci="b1c3", legal_count=20, loss_cp=50)
    game = dict(id=1, tcfd_version=15, rows=[row])
    (tmp_path / "review.json").write_text(json.dumps(dict(games=[game])))
    labels = list(lib[2].trajectories(tmp_path))
    assert [r["unstable"] for r in labels] == [True, False]
    assert not any(r["failed"] for r in labels)
    row["loss_cp"] = 51
    (tmp_path / "review.json").write_text(json.dumps(dict(games=[game])))
    assert all(r["failed"] for r in lib[2].trajectories(tmp_path))


def test_budget_replay_and_episode_isolation(lib, model):
    p = lib[0].Player(model)
    assert 2 * p.budget < 3239
    with pytest.raises(ValueError):
        lib[0].Player(model, budget=1620)
    b = chess.Board()
    b.push_uci("c2c4")
    fen = b.fen()
    before = p.allocator.reader.save(model / "before")
    for limit in [1, 19, 40, 120, 500, 10000]:
        choice = p.choose(b, budget=limit)
        receipt = p.last
        assert choice in b.legal_moves and b.fen() == fen and len(b.move_stack) == 1
        assert receipt["leaves"] <= receipt["budget"] == min(1619, limit)
        assert receipt["leaves"] >= receipt["probes"] + 2 * receipt["reads"]
        assert receipt["probes"] == len(receipt["allocations"])
        assert all(
            0 <= risk <= 1 and 0 <= left < limit and 1 <= k <= width
            for _, risk, left, k, width in receipt["allocations"]
        )
    assert receipt["probes"] > 0 and receipt["dynamic"] > 0
    p.choose(chess.Board("7k/4Q3/6K1/8/8/8/8/8 w - - 0 1"))
    assert p.last["probes"] == p.last["leaves"] == 0
    assert p.last["uncertainty"] is None and not p.last["allocations"]
    assert p.choose(b) == choice and p.last == receipt
    after = p.allocator.reader.save(model / "after")
    with np.load(before) as a, np.load(after) as z:
        assert set(a) == set(z)
        for key in a:
            np.testing.assert_array_equal(a[key], z[key])


def test_static_reuse_and_control_charge(lib, model):
    p = lib[0].Player(model)
    p.allocator = lib[3].Neutral(model)
    b = chess.Board()
    p.choose(b)
    assert p.last["probes"] > 0 and p.last["uncertainty"] == 0.5
    p.static_values = {}
    p.leaves = p.static_hits = 0
    assert p._static(b) == p._static(b)
    assert p.leaves == p.static_hits == 1


def test_resampling_unit_is_game(lib):
    from benchmarks.tcfd import evidence16, transfer16

    rows = [
        dict(game=i, choices={p: dict(success=p != "16" or i != 2) for p in transfer16.POLICIES})
        for i in (1, 1, 1, 2, 3, 4, 4)
    ]
    result = evidence16.bootstrap(rows, 1521)
    assert result["lower95"] == transfer16._bootstrap(rows)["lower95"]
    assert not result["passed"]
    with pytest.raises(ValueError):
        evidence16.bootstrap(rows[:3], 1621)
    rows[0]["game"] = 31
    with pytest.raises(ValueError):
        evidence16.bootstrap(rows, 1621)


def test_graph_counts_and_telemetry(lib, tmp_path, monkeypatch):
    from benchmarks.tcfd import timeline16

    report = dict(
        current=dict(
            auto=dict(losses=0, at_risk=0, violations=0, decisions=1, reads=1, opportunities=1)
        ),
        minutes=1,
        strict_horizons=[],
        gaps=[],
        start_utc_s=0,
    )
    monkeypatch.setattr(timeline16.mission12, "verify", lambda d: report)
    monkeypatch.setattr(timeline16.mission12, "_initial", lambda header: report)
    monkeypatch.setattr(timeline16.mission12, "_record", lambda r, row: None)
    (tmp_path / "dialogues.jsonl").write_text("{}\n{}\n")
    monitor = tmp_path / "monitor.jsonl"
    sample = dict(
        pid=1,
        monotonic_ns=1,
        unix_ns=1,
        mem_total_bytes=4,
        mem_used_bytes=2,
        rss_bytes=1,
        peak_rss_bytes=2,
        gpu_util_percent=None,
        vram_used_bytes=None,
        vram_total_bytes=None,
    )
    row = json.dumps(dict(sample=sample, alive=True, interval=None)) + "\n"
    monitor.write_text(row + "{")
    data = timeline16.snapshot(tmp_path, monitor)[1]
    assert data["minutes"][0]["auto"] == [0, 0, 0, 1, 1, 1]
    assert data["samples"][0]["gpu_joules"] is None
    monitor.write_text(row + row)
    with pytest.raises(ValueError, match="invalid sample"):
        timeline16.snapshot(tmp_path, monitor)
