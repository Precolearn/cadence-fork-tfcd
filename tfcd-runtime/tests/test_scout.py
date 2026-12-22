import numpy as np
import pytest

from tfcd import grove as g
from tfcd import movement as m
from tfcd.landmarks import Anchors, projection
from tfcd.motion_data import development, foundation, prompt
from tfcd.scout import Reader, Teacher, add, choose, combine


def signals(n=32):
    rng = np.random.default_rng(870998)
    return rng.integers(-4400, 4400, size=(n, 25, 3, 3), dtype=np.int16)


def names(samples):
    return tuple((str(i // 3), m.describe(a)) for i, a in enumerate(samples))


def test_permutation_of_each_device_keeps_relative_measurements():
    frames = signals()
    axes = np.array([[[0, 2, 1], [2, 1, 0], [1, 0, 2]]])
    sign = np.array([[[1, -1, -1], [-1, 1, -1], [1, 1, -1]]], dtype=np.int16)
    other = np.take_along_axis(frames, axes[None], axis=3) * sign
    data = names(frames)
    moved = names(other)
    assert data != moved
    for n in (11, 12):
        keys = tuple("0123")
        a = Anchors.learn(keys, data[:n])
        b = Anchors.learn(keys, moved[:n])
        for x, y in zip(data, moved, strict=True):
            assert a.transform(x[1]) == b.transform(y[1])
    assert projection((0,) * 3, (1, 2, 3)) == 0
    assert projection((-2, 3, -1), (2, -3, 1)) == -1024
    with pytest.raises(ValueError):
        Anchors.learn(("0", "1", "2", "3"), data[:6])


def test_withheld_parts_are_not_peeked_at():
    data = names(signals())
    forest = g.Forest.fit(data)
    n = 0
    for _, row in data:
        full = forest.vote(row)
        assert full.label == forest.without(row, 0)
        assert forest.without(row, 7) is None
        assert sum(full.votes) == g.VOTERS
        assert [full.votes[k] for k in range(len(forest.words))] == [
            sum(t.walk(row)[0] == j for t in forest.trees) for j in range(len(forest.words))
        ]
        for mask in range(1, 7):
            result = forest.without(row, mask)
            if result is None:
                continue
            n += 1
            for _, v in data:
                new = tuple(v[k] if mask >> (k // m.BAND) & 1 else a for k, a in enumerate(row))
                assert forest.vote(new).label == result
    assert n >= 1
    with pytest.raises(ValueError):
        forest.without(data[0][1], 8)
    with pytest.raises(ValueError):
        forest.vote(())


def test_stale_answer_and_fifo():
    reader = Reader.build(Teacher())
    items = tuple(reader.observe(prompt(1, i)[0], i) for i in range(20))
    assert all(x.outcome.label is None for x in items)
    with pytest.raises(ValueError):
        choose(items[:-1], ())
    item = items[choose(items, ()).slot]
    taught = reader.learned(item, "新詞")
    with pytest.raises(ValueError):
        taught.learned(item, "舊答案")
    with pytest.raises(ValueError):
        reader.learned(item, "空 格")
    bank = ()
    for i in range(19):
        bank = add(bank, "移動", (i,) * 30)
    assert len(bank) == 16 and bank[0][1] == (3,) * 30
    assert len(combine(bank, bank[:1])) == 13 and len(combine(bank, bank[:4])) == 4
    many = tuple((str(i), (0,) * 30) for i in range(24))
    with pytest.raises(ValueError):
        add(many, "額外", (0,) * 30)


def test_development_features_only():
    t = foundation()
    assert t.landmarks and len(t.donors) == 112
    assert len(development()) == 8278
    assert prompt(3, 2441) == development()[-1]
    with pytest.raises(ValueError):
        prompt(4, 0)
    with pytest.raises(ValueError):
        prompt(0, 0)
    with pytest.raises(ValueError):
        prompt(2, -1)
    tree = g.Forest.fit(t.donors)
    assert all(len(t.nodes) < 112 for t in tree.trees)
    assert all(k in t.landmarks.names for k in ("躺臥", "坐姿"))
    assert all(t.landmarks.term(i) for i in range(30))
    assert all(0 <= b.feature < m.WIDTH for t in tree.trees for b in t.nodes)
