"""Read-only projections, rematches and measurement privacy."""

import json

import pytest

pytest.importorskip("chess")
a = pytest.importorskip("benchmarks.tcfd.arena15")
w = pytest.importorskip("benchmarks.tcfd.watch15")


def test_dynamic_rounds_and_sensor_projection(tmp_path):
    assert w.snapshot(tmp_path)["games"] == []
    a.prepare(tmp_path)
    data, board = a.load(tmp_path / "game3")
    a._append(
        data,
        board,
        board.parse_san("Nf3"),
        "tcfd",
        1,
        1,
        depth=4,
        hits=7,
        energy=dict(cpu_joules=1.25, gpu_joules=None, dram_joules=0),
        meter=dict(stop=dict(rss_bytes=500, pid=123)),
    )
    a._publish(tmp_path, data, board, "moved")
    a._new(tmp_path, 21, 3, 2, attempt=1, parent=3)
    a._new(tmp_path, 22, 21, 3)
    state = w.snapshot(tmp_path, focus=3)
    assert state["numbers"] == list(range(1, 23))
    first, second, third, fourth = state["games"][:4]
    assert first["white"] == second["black"] == "TCFD 14"
    assert third["white"] == fourth["black"] == "TCFD 15"
    assert "frames" not in first
    last = third["frames"][-1]
    assert (last["depth"], last["hits"]) == (4, 7)
    assert (last["cpu_joules"], last["dram_joules"], last["gpu_joules"]) == (1.25, 0, None)
    assert last["rss_bytes"] == 500 and "pid" not in last
    extra, playoff = state["games"][-2:]
    assert (extra["phase"], extra["parent"], playoff["phase"]) == ("rematch", 3, "playoff")
    assert w.ROUTE.fullmatch("/state?game=22")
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
    assert "omit-process" not in doc and doc.count('"frames":') == 20
    assert '"rss_bytes":200' in doc and "{{" not in doc


def test_invalid_seats_isolated(tmp_path):
    a.prepare(tmp_path)
    data, _ = a.load(tmp_path / "game3")
    data["tcfd_version"] = 14
    a._write(tmp_path / "game3" / "match.json", data)
    assert w.snapshot(tmp_path)["unavailable"] == [3]
    with pytest.raises(SystemExit):
        w.main(["--dir", str(tmp_path), "--export", str(tmp_path / "invalid.html")])
