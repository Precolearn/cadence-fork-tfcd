"""Isolated checks for the paired 16 depth protocol. No benchmark data needed."""

from pathlib import Path

import pytest

chess = pytest.importorskip("chess")


@pytest.fixture
def depth(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import depth16

    return depth16


def series():
    def scores(hits):
        cases = []
        for d in (1, 3, 5, 7):
            for i in range(20):
                cases.append(dict(id=len(cases) + 1, fen=str(d), depth=d, correct=i < hits))
        return dict(
            cases=cases,
            correct=4 * hits,
            by_depth={d: dict(correct=hits, total=20) for d in (1, 3, 5, 7)},
        )

    return [
        dict(v14=scores(20), v15=scores(17), v16=scores(19), agent=scores(15)) for _ in range(2)
    ]


def test_primary_and_secondary_gates_are_distinct(depth):
    result = depth.assess(series())
    assert result["passed"]
    primary = result["paired"]["v14"]
    assert primary["all"]["n"] == 160 and primary["deepest"]["n"] == 40
    assert primary["all"]["losses"] == 8 and primary["deepest"]["losses"] == 2
    assert primary["all"]["delta"] == pytest.approx(-0.05)
    assert not primary["all"]["noninferior"]
    assert result["paired"]["v15"]["all"]["gains"] == 16
    assert result["paired"]["agent"]["all"]["delta"] == pytest.approx(0.2)
    blocks = series()
    blocks[1]["v14"]["cases"][0]["id"] = 3
    with pytest.raises(ValueError, match="unpaired"):
        depth.paired(blocks, [7])


@pytest.fixture
def position(depth, monkeypatch, tmp_path):
    class Stub:
        def choose(self, board):
            self.last = dict(depth=1, leaves=0, nodes=4)
            return board.parse_san("Qg7#")

    path = tmp_path / "ladder"
    path.mkdir()
    depth.write(path / "positions.json", [dict(id=1, fen="7k/8/5KQ1/8/8/8/8/8 w - - 0 1")])
    monkeypatch.setattr(depth, "_players", lambda model: {key: Stub() for key in depth.ARMS})
    monkeypatch.setattr(depth, "freeze", lambda root: dict(model="test"))
    counter = iter(range(1, 64))
    monkeypatch.setattr(depth.meter15, "sample", lambda: dict(monotonic_ns=next(counter)))
    return path


def test_predict_blind_then_verify_positions_and_keep_illegal_agent(depth, position):
    # There are no truth, agent or model files at prediction time.
    outputs = depth.predict(position)
    assert set(outputs["answers"]) == {"v14", "v15", "v16"}
    depth.write(position / "predictions.json", outputs)
    (row,) = depth.read(position / "positions.json")
    depth.write(position / "truth.json", [dict(**row, depth=1, uci="g6g7")])
    (position / "agent.txt").write_text("1 a1a8\n")
    scores = depth.grade(position)
    assert scores["agent"]["legal"] == 0 and scores["agent"]["total"] == 1
    assert scores["v16"]["correct"] == 1 and scores["v16"]["cost"]["cpu_joules"] is None
    (position / "positions.json").write_text("[]")
    with pytest.raises(ValueError, match="changed inputs"):
        depth.grade(position)


def test_validate_raw_measurements_and_budgets(depth, position):
    example = depth.predict(position)["answers"]["v16"][0]
    example["leaves"] = example["search"]["leaves"] = 1620
    with pytest.raises(ValueError, match="budget"):
        depth._cost("v16", [example])
    assert depth._cost("v14", [example])["leaves"] == 1620
    example["energy"]["dram_joules"] = 0
    with pytest.raises(ValueError, match="energy"):
        depth._cost("v14", [example])


def test_reject_wrong_size_or_symmetric_collision(depth, position):
    with pytest.raises(ValueError, match="80"):
        depth.check_sets(position.parent)
    board = chess.Board(depth.read(position / "positions.json")[0]["fen"])
    rows = [dict(id=i + 1, fen=(board.mirror() if i % 2 else board).fen()) for i in range(80)]
    (position / "positions.json").unlink()
    depth.write(position / "positions.json", rows)
    with pytest.raises(ValueError, match="duplicate"):
        depth.check_sets(position.parent)


def test_frozen_source_and_both_model_inputs(depth, tmp_path):
    directory = tmp_path / "arena" / "model"
    directory.mkdir(parents=True)
    for name in ("risk.npz", "path.npz"):
        (directory / name).write_bytes(b"synthetic model digest fixture")
    original = depth.freeze(tmp_path)
    assert {"budget16.py", "strategy16.py", "risk.npz", "path.npz"} <= set(original)
    for key in ("risk.npz", "path.npz"):
        (directory / key).write_bytes(b"changed")
        assert depth.freeze(tmp_path)[key] != original[key]
