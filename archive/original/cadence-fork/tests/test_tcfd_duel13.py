"""Verify the mixed-version agent duel with deterministic offline players."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

import benchmarks.tcfd

chess = pytest.importorskip("chess")
d = pytest.importorskip("benchmarks.tcfd.duel13")


@pytest.fixture(autouse=True)
def players(monkeypatch):
    class White:
        def __init__(self, seed, memory=None):
            assert seed == 21
            self.memory = memory

        def choose(self, board):
            assert board.turn
            self.last = {"leaves": 14, "reason": "test"}
            if self.memory is not None:
                self.last.update(depth=4, hits=self.memory["hits"])
            return board.parse_uci({0: "f2f3", 2: "g2g4"}[board.ply()])

    monkeypatch.setattr(d.rules, "Player", White)
    monkeypatch.setattr(benchmarks.tcfd, "strategy13", SimpleNamespace(Player=White), raising=False)
    monkeypatch.setattr(d.store.grok12, "_exchange", lambda *a: pytest.fail("network"))


def queue(folder):
    (folder / "replies").mkdir(exist_ok=True)
    for ply, uci in [(1, "e7e5"), (3, "d8h4")]:
        d.store.write(d.duel12._reply_file(folder, ply), uci + "\n")


def test_v12_live_submissions_and_canonical_replay(tmp_path, capsys):
    args = ["--dir", str(tmp_path)]
    d.main([*args, "--prepare", "--version", "12"])
    with ThreadPoolExecutor(max_workers=1) as pool:
        done = pool.submit(d.main, [*args, "--play", "--delay", "0"])
        try:
            d.duel12.read_turn(tmp_path, timeout=5)
            d.duel12.submit(tmp_path, 1, "e7e5")
            d.duel12.read_turn(tmp_path, after=1, timeout=5)
            d.main([*args, "--reply", "3", "d8h4"])
            done.result(timeout=5)
        finally:
            if not done.done():
                queue(tmp_path)
    data, board = d._load(tmp_path)
    assert board.is_checkmate() and data["white"] == "TCFD 12"
    assert data["opponent"] == "agent" and data["requests"] == []
    assert [m["depth"] for m in data["moves"]] == [2, None, 2, None]
    assert [m["hits"] for m in data["moves"]] == [0, None, 0, None]
    assert all(m["seconds"] >= 0 for m in data["moves"])
    for m in data["moves"][1::2]:
        assert m["meter"] is m["cpu_s"] is m["joules"] is m["search"] is None
    capsys.readouterr()
    d.main([*args, "--verify"])
    assert json.loads(capsys.readouterr().out) == {"white": 2, "black": 2, "result": "0-1"}


def test_v13_frozen_memory_and_verified_decisions(tmp_path):
    memory = tmp_path / "source.json"
    memory.write_text('{"hits": 3}\n', encoding="utf-8")
    folder = tmp_path / "game"
    d.prepare(folder, 13, memory)
    assert (folder / "memory.json").read_bytes() == memory.read_bytes()
    memory.write_text('{"hits": 42}', encoding="utf-8")
    queue(folder)
    d.play(folder, delay=0)
    data, board = d._load(folder)
    assert board.is_checkmate() and data["white"] == "TCFD 13"
    assert d.verify(folder)["result"] == "0-1"
    with pytest.raises(ValueError):
        d.rules.resume(folder / "game.pgn")
    for m in data["moves"][::2]:
        assert m["hits"] == 3 and m["depth"] == 4 and m["leaves"] == 14
        assert m["search"] == {"leaves": 14, "reason": "test", "depth": 4, "hits": 3}
    d.store.write(folder / "memory.json", '{"hits": 3}')
    with pytest.raises(ValueError, match="memory"):
        d.verify(folder)


def test_meter_intervals_exclude_delay_and_black_wait(tmp_path, monkeypatch):
    d.prepare(tmp_path, 12)
    queue(tmp_path)
    clock = SimpleNamespace(value=0.0)

    def wait(seconds):
        clock.value += seconds

    def sample():
        tick = int(clock.value * 1000)
        zone = "intel-rapl:0/package-0"
        return dict(
            monotonic_ns=tick * 10**6, energy_uj={zone: tick}, max_energy_range_uj={zone: 10**7}
        )

    actual = d.rules.Player.choose

    def think(self, board):
        wait(0.25)
        return actual(self, board)

    monkeypatch.setattr(d.rules.Player, "choose", think)
    fake_time = SimpleNamespace(
        monotonic=lambda: clock.value,
        process_time=lambda: clock.value,
        time=lambda: clock.value,
        sleep=wait,
    )
    monkeypatch.setattr(d, "time", fake_time)
    monkeypatch.setattr(d.meter, "sample", sample)
    d.play(tmp_path, delay=10)
    assert clock.value == 20.5
    data, _ = d._load(tmp_path)
    for row in data["moves"][::2]:
        assert row["seconds"] == row["cpu_s"] == 0.25
        assert row["joules"] == pytest.approx(0.00025)
        assert (
            row["meter"]["stop"]["monotonic_ns"] - row["meter"]["start"]["monotonic_ns"]
            == 250_000_000
        )
    assert d.verify(tmp_path)["black"] == 2


def test_no_energy_counter_never_substitutes_zero(tmp_path, monkeypatch):
    d.prepare(tmp_path, 12)
    queue(tmp_path)
    monkeypatch.setattr(
        d.meter,
        "sample",
        lambda: dict(monotonic_ns=d.time.monotonic_ns(), energy_uj=None, max_energy_range_uj=None),
    )
    d.play(tmp_path, 0)
    data, _ = d._load(tmp_path)
    assert all(row["joules"] is None for row in data["moves"])
    d.verify(tmp_path)
    data["moves"][0]["joules"] = 0
    d.store.write(tmp_path / "match.json", json.dumps(data))
    with pytest.raises(ValueError):
        d.verify(tmp_path)


def test_pause_then_resume_checks_white_and_black_evidence(tmp_path):
    d.prepare(tmp_path, 12)
    queue(tmp_path)
    path = d.duel12._reply_file(tmp_path, 3)
    path.write_text("0000")
    with pytest.raises(ValueError):
        d.play(tmp_path, delay=0)
    data, board = d._load(tmp_path)
    assert data["state"] == "paused" and board.ply() == 3
    with pytest.raises(ValueError):
        d.verify(tmp_path)
    path.write_text("d8h4\n")
    d.play(tmp_path, delay=0)
    d.verify(tmp_path)
    path.write_text("e5e4\n")
    with pytest.raises(ValueError, match="mismatch"):
        d.verify(tmp_path)
    path.write_text("d8h4\n")
    data, _ = d._load(tmp_path)
    data["moves"][0]["search"]["leaves"] = 999
    d.store.write(tmp_path / "match.json", json.dumps(data))
    with pytest.raises(ValueError, match="search"):
        d.verify(tmp_path)


def test_prepare_requires_declared_version_and_matching_memory(tmp_path):
    for version, memory in [(12, tmp_path), (13, None), (99, None)]:
        with pytest.raises(ValueError):
            d.prepare(tmp_path, version, memory)
    d.prepare(tmp_path, 12)
    with pytest.raises(ValueError):
        d.prepare(tmp_path, 12)
    with pytest.raises(ValueError):
        d.play(tmp_path, float("nan"))
