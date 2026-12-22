import hashlib
from dataclasses import replace

import numpy as np
import pytest

from tfcd.dormant import HEAD, Circuit, _factors, _gain, allocate, design, offers, order, permitted
from tfcd.regions import _ridge


def band(count, rng):
    x = np.zeros((count, 80))
    x[:, 0] = 1.0
    x[:, 1] = rng.uniform(-3, 3, size=count)
    return x, np.digitize(x[:, 1], [-2, -1, 0, 1, 2])


@pytest.fixture(scope="module")
def experiment():
    rng = np.random.default_rng(123)
    x, y = band(1200, rng)
    t, v = band(300, rng)
    return allocate("waist", x, y, t, v), t, v


def test_grow_only_on_independent_validation(experiment):
    bank, t, v = experiment
    assert 0 < bank.selected.model.slots <= 64
    assert sum(bank.selected.hits) > sum(bank.base.hits)
    model = bank.selected.model
    state = model.pack()
    restored = Circuit.restore(state, "waist")
    assert restored.pack() == state and len(state) == len(bank.base.model.pack())
    assert np.array_equal(model.scores(t), restored.scores(t))
    assert np.array_equal(np.bincount(v[model.scores(t).argmax(1) == v], minlength=6), bank.selected.hits)
    assert sum(s.motor.c_upper > 0 for s in model.solvers) > 0
    assert all(s.weighted.certified and float(s.motor.c_upper) <= 0.66 for s in model.solvers)
    assert np.max(abs(model.scores(t) - model.scores(t, feedback=False))) > 0
    with pytest.raises(ValueError):
        Circuit.restore(state, "pocket")
    with pytest.raises(ValueError):
        Circuit.restore(state[:-1], "waist")
    body = bytearray(state[32:])
    body[HEAD.size + 79] = 6
    with pytest.raises(ValueError):
        Circuit.restore(hashlib.sha256(body).digest() + bytes(body), "waist")


def test_latches_and_rejected_candidate_cannot_change_parent(experiment):
    bank, t, _ = experiment
    parent, child = bank.entries[0].model, bank.entries[1].model
    raw = parent.pack()
    parent.check_preparation(child, t)
    p, b = _factors(child.columns)
    assert not np.any(_gain(p, b, child.slots, 0))
    assert np.array_equal(_gain(p, b, child.slots, child.slots), child.columns)
    with pytest.raises(ValueError):
        child.check_preparation(parent, t)
    with pytest.raises(ValueError):
        replace(parent, columns=np.full_like(parent.columns, 1.8))
    w = child.columns.copy()
    w[:, : child.slots] = 1.8
    with pytest.raises(ValueError):
        replace(child, columns=w)
    assert parent.pack() == raw
    with pytest.raises(ValueError):
        parent.columns.setflags(write=True)
    with pytest.raises(ValueError):
        parent.scores(np.zeros((5, 80)))


def test_conservative_thresholds_and_missing_class():
    assert permitted((101, 100), (100, 99), (200, 200))
    assert not permitted((100, 100), (100, 99), (200, 200))
    assert not permitted((120, 89), (100, 100), (200, 200))
    with pytest.raises(ValueError):
        permitted((1, 0), (1, 0), (2, 0))


def test_greedy_pivot_agrees_with_bruteforce_ridge():
    rng = np.random.default_rng(421)
    z = rng.normal(size=(160, 80))
    z[:, 0] = 1
    goals = rng.random((len(z), 6))
    h = design(z, offers()[:70])
    ranking = order(z, h, goals)
    assert len(set(ranking)) == 64
    previous = []
    for idx in ranking[:3]:
        costs = []
        for j in range(h.shape[1]):
            if j in previous:
                costs.append(np.inf)
                continue
            matrix = np.column_stack((z, h[:, [*previous, j]]))
            weights = _ridge(matrix, goals)
            costs.append(
                np.sum((matrix @ weights - goals) ** 2) / len(z) + 0.001 * np.sum(weights[1:] ** 2)
            )
        assert idx == int(np.argmin(costs))
        previous.append(int(idx))
