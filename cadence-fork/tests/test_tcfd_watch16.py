"""Read-only projections, rematches and measurement privacy."""

import hashlib
import json

import pytest

pytest.importorskip("chess")
a = pytest.importorskip("benchmarks.tcfd.arena16")
w = pytest.importorskip("benchmarks.tcfd.watch16")


def test_dynamic_rounds_and_sensor_projection(tmp_path):
    assert w.snapshot(tmp_path)["games"] == []
    a.prepare(tmp_path)
    data, board = a.load(tmp_path / "game5")
    a._append(
        data,
        board,
        board.parse_san("d4"),
        "tcfd",
        1,
        1,
        depth=4,
        hits=7,
        search=dict(
            uncertainty=0.425,
            dynamic=3,
            reserve=51,
            budget=512,
            peak=8,
            allocations=[[3, 0.61, 401, 10, 24], [4, 0.425, 107, 6, 24]],
            private="unsafe",
        ),
        energy=dict(cpu_joules=1.25, gpu_joules=None, dram_joules=0),
        meter=dict(stop=dict(rss_bytes=500, pid=123)),
    )
    a._publish(tmp_path, data, board, "moved")
    a._new(tmp_path, 31, 5, 2, attempt=1, parent=5)
    a._new(tmp_path, 32, 33, 3)
    state = w.snapshot(tmp_path, focus=5)
    assert state["numbers"] == list(range(1, 33))
    first, second, third, fourth, fifth, sixth = state["games"][:6]
    assert first["white"] == second["black"] == "TCFD 14"
    assert third["white"] == fourth["black"] == "TCFD 15"
    assert "frames" not in first
    assert fifth["white"] == sixth["black"] == "TCFD 16"
    last = fifth["frames"][-1]
    assert (last["depth"], last["hits"]) == (4, 7)
    assert (last["cpu_joules"], last["dram_joules"], last["gpu_joules"]) == (1.25, 0, None)
    assert last["rss_bytes"] == 500 and "pid" not in last
    assert last["uncertainty"] == 0.425 and last["dynamic"] == 3
    assert (last["reserve"], last["budget"], last["peak"]) == (51, 512, 8)
    assert last["allocation"] == dict(horizon=4, left=107, full=6, width=24)
    assert "unsafe" not in json.dumps(state)
    extra, playoff = state["games"][-2:]
    assert (extra["phase"], extra["parent"], playoff["phase"]) == ("rematch", 5, "playoff")
    assert w.ROUTE.fullmatch("/state?game=32")
    assert not w.ROUTE.fullmatch("/state?game=../2")


def test_monitor_partial_append_and_export(tmp_path):
    a.prepare(tmp_path)
    path = tmp_path / "monitor.jsonl"
    row = dict(
        sample=dict(unix_ns=2000000000, rss_bytes=200, pid="omit-process"),
        interval=dict(elapsed_s=60, dram_joules=None),
        alive=True,
    )
    path.write_text(json.dumps(row) + '\n{"sample":')
    monitor = w.snapshot(tmp_path, meter=path)["meter"]
    assert monitor["at"] == 2 and monitor["elapsed_s"] == 60
    assert monitor["dram_joules"] is None and "pid" not in monitor
    out = tmp_path / "watch.html"
    w.main(["--dir", str(tmp_path), "--meter", str(path), "--export", str(out)])
    doc = out.read_text()
    assert "omit-process" not in doc and doc.count('"frames":') == 30
    assert '"rss_bytes":200' in doc and "{{" not in doc


def test_invalid_seats_isolated(tmp_path):
    a.prepare(tmp_path)
    data, _ = a.load(tmp_path / "game5")
    data["tcfd_version"] = 14
    a._write(tmp_path / "game5" / "match.json", data)
    assert w.snapshot(tmp_path)["unavailable"] == [5]
    with pytest.raises(SystemExit):
        w.main(["--dir", str(tmp_path), "--export", str(tmp_path / "invalid.html")])


def test_no_invented_adjustments():
    f = w._cost(dict(actor="tcfd", search=dict(uncertainty=1.3, dynamic=-1, reserve=False)))
    assert f["uncertainty"] is f["dynamic"] is f["reserve"] is f["budget"] is None
    f = w._cost(dict(actor="tcfd", search=dict(uncertainty=0.0, dynamic=0, reserve=0)))
    assert f["uncertainty"] == f["dynamic"] == f["reserve"] == 0


def test_review_bound_to_exact_pgn(tmp_path):
    a.prepare(tmp_path)
    folder = tmp_path / "game5"
    data, board = a.load(folder)
    for i, uci in enumerate("f3g1 f6g8 g1f3 g8f6 f3g1 f6g8 g1f3 g8f6".split()):
        if board.outcome(claim_draw=True):
            break
        a._append(
            data, board, board.parse_uci(uci), "tcfd" if board.turn else "agent", i // 2 + 1, 1
        )
    a._publish(tmp_path, data, board, "over")
    game = w.snapshot(tmp_path, focus=5)["games"][4]
    assert game["result"] == "1/2-1/2"
    rows = [dict(uci=record["uci"], alternative=None) for record in data["moves"]]
    rows[data["opening_plies"]].update(alternative="d4", actual_cp=-5, alternative_cp=8, loss_cp=13)
    scores = dict(planning=[0, 0], memory=[0, 0], recovery=[0, 0], counterfactual=[0, 1])
    report = dict(
        engine="test", rows=rows, pgn_sha256="wrong", summary=dict(white=scores, black=scores)
    )
    a._write(folder / "judge.json", report)
    assert w.snapshot(tmp_path, focus=5)["games"][4] == game
    report["pgn_sha256"] = hashlib.sha256(game["pgn"].encode()).hexdigest()
    a._write(folder / "judge.json", report)
    review = w.snapshot(tmp_path, focus=5)["games"][4]
    assert review["engine"] == "test"
    assert review["frames"][data["opening_plies"] + 1]["alt"]["uci"] == "d2d4"
    assert game["frames"][-1]["fen"] == review["frames"][-1]["fen"]
