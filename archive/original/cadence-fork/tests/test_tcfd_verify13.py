"""Training-chain tampering, replay separation and accounting."""

import hashlib
import json

import pytest

chess = pytest.importorskip("chess")
v = pytest.importorskip("benchmarks.tcfd.verify13")


def sample(n):
    key = "amd-rapl:0/package-0"
    return dict(monotonic_ns=n, energy_uj={key: n * 1000}, max_energy_range_uj={key: 100000})


def pair(i):
    return dict(start=sample(2 * i), stop=sample(2 * i + 1))


def write(path, data):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data))


def test_inclusive_charges_learning_and_all_white_plies(tmp_path):
    updates = [dict(meter=pair(i), leaves=100, cpu_s=0.3) for i in (0, 3, 6)]
    for game, idx in ((2, 1), (3, 4)):
        white = [dict(meter=pair(i)) for i in (idx, idx + 1)]
        write(tmp_path / f"game{game}/match.json", dict(moves=[white[0], {}, white[1]]))
    cost = dict(total=dict(leaves=60, cpu_s=0.4), successes=2)
    charge = v._inclusive(tmp_path, cost, updates[:2])
    assert charge["per_success"] == dict(cpu_s=0.5, leaves=130, joules=0.003)
    final = v._inclusive(tmp_path, cost, updates)
    assert final["total"]["leaves"] == 360
    assert final["per_success"]["joules"] == pytest.approx(0.0035)
    updates[-1]["meter"]["start"]["energy_uj"] = None
    assert v._inclusive(tmp_path, cost, updates)["per_success"]["joules"] is None
    cost["successes"] = 0
    assert set(v._inclusive(tmp_path, cost, updates)["per_success"].values()) == {None}
    with pytest.raises(ValueError, match="order"):
        v._inclusive(tmp_path, cost, updates[::-1])


def test_next_memory_link_and_gates(tmp_path):
    pgn = tmp_path / "prior/game.pgn"
    pgn.parent.mkdir()
    game = chess.Board()
    for san in "f3 e5 g4 Qh4#".split():
        game.push_san(san)
    pgn.write_text(v.chess12.pgn(game))
    state = v.strategy13.empty()
    _, result = v.strategy13.learn(game)
    result.update(
        seed=21,
        source_sha256=hashlib.sha256(pgn.read_bytes()).hexdigest(),
        after=state,
        cpu_s=0.3,
        meter=pair(0),
        joules=0.001,
    )
    write(tmp_path / "memory1.json", state)
    write(tmp_path / "learn1.json", result)
    frozen = tmp_path / "game2/memory.json"
    write(frozen, state)
    assert v._update(tmp_path, 1, state) == result
    write(frozen, dict(state, counts=[1] * 6))
    with pytest.raises(ValueError, match="approved"):
        v._update(tmp_path, 1, state)
    write(frozen, state)
    for field, value in (
        ("accepted", True),
        ("leaves", 1),
        ("joules", 0),
        ("source_sha256", "changed"),
    ):
        write(tmp_path / "learn1.json", {**result, field: value})
        with pytest.raises(ValueError, match="receipt"):
            v._update(tmp_path, 1, state)
