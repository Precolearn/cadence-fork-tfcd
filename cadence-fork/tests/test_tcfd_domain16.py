"""Unpruned independent checks on small fixtures outside the held-out domains."""

import json
import random

import pytest

from benchmarks.tcfd import domain16 as d


def enumerate_costs(task, state):
    # Exhaust every move and every fault timing, without a dynamic program.
    def branch(action, fault):
        successor, cost = d._step(task, state, action, fault)
        return cost + min(enumerate_costs(task, successor), default=0)

    return [
        max(branch(action, f) for f in range(1 + state[-1])) for action in d._actions(task, state)
    ]


@pytest.mark.parametrize("family", d.DOMAINS)
def test_exact_matches_alternating_game_tree(family):
    task = d._case(family, random.Random(17))
    if family == "schedule":
        task["jobs"] = task["jobs"][:4]
    result = enumerate_costs(task, d._root(task))
    assert result == d._exact(task)
    assert d._bound(task, d._root(task)) <= min(result)


@pytest.mark.parametrize("arm", d.ARMS)
@pytest.mark.parametrize("family", d.DOMAINS)
def test_each_expansion_and_read_is_charged(monkeypatch, arm, family):
    task = d._case(family, random.Random(4))
    count = []

    def reader(trace, width, cap):
        count.append("risk")
        assert cap == 96 and trace[0][3] == width
        return 0.85

    step = d._step

    def charge(*args):
        count.append("state")
        return step(*args)

    monkeypatch.setattr(d, "_step", charge)
    monkeypatch.setattr(d, "_exact", lambda *_: pytest.fail("oracle reached from planner"))
    groups, trace = d._scan(task)
    allocator = d.budget16.Allocator(None)
    monkeypatch.setattr(allocator, "risk", reader)
    result = d._finish(task, groups, trace, allocator, arm, trace)
    assert len(count) == result["work"] <= 96
    assert result["reads"] == count.count("risk") == int(arm != "fixed")
    assert result["scored"] == count.count("state")
    assert result["action"] in d._actions(task, d._root(task))


def test_blind_plans_sealed_before_truth(tmp_path, monkeypatch):
    model = tmp_path / "arena/model"
    model.mkdir(parents=True)
    (model / "risk.npz").write_bytes(b"fixture")
    monkeypatch.setattr(
        d.budget16.Allocator, "__init__", lambda self, model: setattr(self, "reader", None)
    )
    monkeypatch.setattr(d, "SEEDS", (41,))
    monkeypatch.setattr(d, "CASES", 3)
    make = d._case

    def small(family, rng):
        task = make(family, rng)
        if family == "schedule":
            task["jobs"] = task["jobs"][:4]
        return task

    monkeypatch.setattr(d, "_case", small)
    oracle = d._exact
    path = tmp_path / "domain.json"

    def check(task):
        frozen = json.loads(path.read_bytes())
        assert frozen["phase"] == "predicted" and "truth" not in frozen
        assert all(set(r["choices"]) == set(d.ARMS) for r in frozen["plans"])
        return oracle(task)

    with monkeypatch.context() as context:
        context.setattr(d, "_exact", check)
        saved = d.run(tmp_path)
    assert d.verify(tmp_path)["summary"] == saved["summary"]
    for row in saved["plans"]:
        assert row["shuffle_index"] != row["index"]
        assert row["choices"]["matched"]["action"] == row["choices"]["transfer"]["action"]
    with pytest.raises(ValueError, match="exist"):
        d.run(tmp_path)
    saved["plans"][0]["choices"]["transfer"]["action"] = -1
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="plans"):
        d.verify(tmp_path)
