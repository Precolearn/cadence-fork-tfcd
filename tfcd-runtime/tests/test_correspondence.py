from copy import deepcopy
from itertools import permutations
from math import factorial

import numpy as np
import pytest

from tfcd.correspondence import Proposal, table, translate
from tfcd.play import Map


def score_without_prefix(bank, observation):
    # Exhaustive keys x labels. No root, prefix propagation or symmetry reduction.
    raw = np.asarray(bank, dtype=np.int16).reshape(-1, 8, 4)
    labels = np.asarray(list(permutations(range(8))), dtype=np.int16)
    totals = np.zeros((32, 8), dtype=np.int64)
    families = set()
    for n, transition in enumerate(raw):
        for order in permutations(range(4)):
            ok = labels
            for i, z in enumerate(observation.cells):
                if z is not None:
                    ok = ok[transition[ok[:, i // 4], order[i % 4]] == ok[:, z]]
                    if not len(ok):
                        break
            if not len(ok):
                continue
            families.add(n)
            inverse = np.argsort(ok, axis=1)
            target = transition[ok][:, :, order]
            outputs = inverse[np.arange(len(ok))[:, None, None], target].reshape(len(ok), -1)
            for i in range(32):
                totals[i] += np.bincount(outputs[:, i], minlength=8)
    return totals, tuple(sorted(families))


@pytest.mark.parametrize("steps", [1, 2, 4, 6, 15])
def test_against_complete_hidden_permutations(steps):
    rng = np.random.default_rng(104)
    bank = tuple(tuple(map(int, rng.integers(8, size=32))) for _ in range(2))
    perm = rng.permutation(8).tolist()
    keys = rng.permutation(4).tolist()
    where = 5
    graph = Map(perm[where])
    for i in range(steps):
        k = (i * i + 2 * i) % 4 if i < 2 else int(rng.integers(4))
        where = bank[1][where * 4 + keys[k]]
        graph.act(k, lambda _, v=perm[where]: v)
    frozen = deepcopy(graph.pack())
    b = translate(bank, graph)
    counts, families = score_without_prefix(bank, graph)
    assert b.families == families and 1 in families
    assert b.count > 0 and all(counts.sum(axis=1) == b.count)
    mixed = b.projection()
    for i, ds in enumerate(counts):
        opts = tuple(np.flatnonzero(ds))
        assert opts == b.options(i)
        assert mixed[i] == (opts[0] if len(opts) == 1 else None)
        if i // 4 not in b.missing:
            assert b.gain(i) == (b.count - int(ds.max()), b.count)
    candidate = b.probe()
    assert graph.pack() == frozen
    if candidate:
        x = graph.here
        for key in candidate.keys[:-1]:
            x = graph.expected(x, key)
            assert x is not None
        cell = x * 4 + candidate.keys[-1]
        assert graph.cells[cell] is None and candidate[1:] == b.gain(cell)
        for path in graph.origins():
            for key in range(4):
                cell = path.states[-1] * 4 + key
                gone = b.count - int(counts[cell].max())
                assert gone * len(candidate.keys) <= candidate.points * (1 + len(path.keys))


def test_unseen_labels_are_not_treated_as_interchangeable_when_blocked():
    reflexive = tuple(x for x in range(8) for k in range(4))
    g = Map(6)
    b = translate((reflexive,), g)
    assert b.count == factorial(8) * factorial(4)
    assert b.projection() == reflexive
    assert b.probe() is None and b.probe(check=True).keys == (0,)
    other = tuple((x + k + 1) % 8 for x in range(8) for k in range(4))
    v = translate((other,), g)
    assert v.options(7) == (0, 2, 3, 4, 5, 6, 7)
    assert v.projection() == tuple(g.cells)
    g.act(3, lambda _: 6)
    empty = translate((other,), g)
    assert not empty.candidates and empty.projection() == tuple(g.cells)
    assert empty.probe().keys == (0,) and not empty.options(27)


def test_root_can_be_earlier_than_current_display():
    down = tuple(min(7, x + 1) for x in range(8) for _ in range(4))
    graph = Map(0)
    for i in range(1, 8):
        graph.act(i % 4, lambda _, v=i: v)
    b = translate((down,), graph)
    assert b.count == 24 and b.projection() == down
    assert b.probe(0, check=True) is None
    assert b.probe(check=True) == Proposal((0,), 0, 24)


def test_incomplete_learning_and_disconnected_records_refused():
    g = Map(0)
    with pytest.raises(ValueError):
        table(g)
    with pytest.raises(ValueError):
        translate((), g)
    with pytest.raises(ValueError):
        translate(((1, 2, 3),), g)
    with pytest.raises(ValueError):
        translate(((True,) * 32,), g)
    g.cells[0] = 0
    g.cells[4] = 1
    with pytest.raises(ValueError):
        translate(((0,) * 32,), g)
    assert Proposal((1,), 1, 2).better(Proposal((0, 2), 3, 4))
    assert Proposal((1,), 2, 4).better(Proposal((2,), 1, 2))
