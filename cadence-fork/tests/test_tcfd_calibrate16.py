"""Check calibration on small, separate fixtures. Never load the live reader."""

import json
import random

import pytest

from benchmarks.tcfd import calibrate16 as c


def test_tied_training_scores_and_empty_bins():
    counts = len(c.WIDTHS)
    record = dict(
        risk=0.25, truth=[10, 11], constant=[0] * counts, matched=[1] * (counts - 1) + [0]
    )
    policy = c._fit([record] * 12)
    assert policy["constant"] == min(c.WIDTHS)
    assert policy["matched"] == max(c.WIDTHS)
    assert policy["calibrated"]["support"] == [0, 0, 12]
    assert policy["calibrated"]["widths"] == [max(c.WIDTHS)] * 3


def test_calibration_uses_relative_regret_and_preserves_order():
    def row(score, index):
        actions = [1] * len(c.WIDTHS)
        actions[index] = 0
        return dict(risk=score, truth=[3, 13], constant=actions, matched=actions)

    policy = c._fit([row(i / 8, i // 3) for i in range(9)])
    assert policy["calibrated"]["widths"] == list(c.WIDTHS[:3])
    a, b = row(0, 0), row(1, 1)
    b["truth"] = [1000, 1100]
    # The second choice saves 100 units, but its relative regret is smaller.
    assert c._best([a, b], "matched") == 2


@pytest.mark.parametrize("kind", c.d.DOMAINS)
def test_frozen_planner_is_reproduced_at_same_breadth(kind):
    reader = c.budget16.Allocator(None)
    task = c.d._case(kind, random.Random(33))
    direct = c._plan(task, reader, "raw")
    matched = c._plan(task, reader, "matched", direct["breadth"])
    table = dict(cuts=[0.1, 0.9], widths=[8, direct["breadth"], 2])
    assert direct == matched == c._plan(task, reader, "calibrated", table)
    assert matched["reads"] == 1 and matched["work"] <= 96
    free = c._plan(task, reader, "constant", 3)
    assert free["reads"] == 0 and free["work"] <= 96


def test_training_frozen_before_test_generation_and_plans_before_truth(monkeypatch, tmp_path):
    path = tmp_path / "calibration.json"
    model = tmp_path / "arena/model"
    model.mkdir(parents=True)
    (model / "risk.npz").write_bytes(b"fixture")
    monkeypatch.setattr(c, "N", 3)
    monkeypatch.setattr(c, "TRAIN", 13)
    monkeypatch.setattr(c, "HELD_OUT", (14, 15))
    monkeypatch.setattr(
        c.budget16.Allocator, "__init__", lambda self, model: setattr(self, "reader", None)
    )
    case = c.d._case

    def small(kind, rng):
        task = case(kind, rng)
        if kind == "schedule":
            task["jobs"] = task["jobs"][:4]
        return task

    monkeypatch.setattr(c.d, "_case", small)
    generate = c._cases
    exact = c.d._exact

    def cases(seeds):
        if seeds == c.HELD_OUT:
            assert json.loads(path.read_bytes())["phase"] == "trained"
        return generate(seeds)

    def oracle(task):
        record = json.loads(path.read_bytes())
        if record["phase"] == "registered":
            assert "plans" not in record
        else:
            assert record["phase"] == "predicted"
            assert len(record["plans"]) == 12
            assert "truth" not in record
        return exact(task)

    with monkeypatch.context() as m:
        m.setattr(c, "_cases", cases)
        m.setattr(c.d, "_exact", oracle)
        result = c.run(tmp_path)
    assert result["summary"] == c.verify(tmp_path)["summary"]
    assert result["training"]["reads"] == 6 * len(c.WIDTHS)
    assert all(r["seed"] in c.HELD_OUT for r in result["plans"])
    with pytest.raises(ValueError):
        c.run(tmp_path)
    result["training"]["policies"]["route"]["constant"] = -1
    path.write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="training"):
        c.verify(tmp_path)
