"""Cross-check every integer statistic, the exact ballot and any claimed early result."""

from dataclasses import replace

import numpy as np
import pytest

from tfcd.glimpse import CODES, DENSE, EARLY, PATHS, RANGE, SQUARED, VOTES, Glimpse, library, snapshot
from tfcd.grove import Branch, Forest, Tree
from tfcd.landmarks import Anchors
from tfcd.motion_data import foundation
from tfcd.movement import BOUND, WIDTH, describe, describe_many
from tfcd.scout import Reader, Teacher


def cases():
    rng = np.random.default_rng(88377)
    v = rng.integers(-BOUND, BOUND + 1, (304, 25, 3, 3), dtype=np.int16)
    v[:4] = 0
    v[1] = BOUND
    v[2] = -BOUND
    v[3, ::2] = BOUND
    v[3, 1::2] = -BOUND
    v[4:28] = rng.integers(-4, 5, v[4:28].shape, dtype=np.int16)
    v[28:56] = rng.integers(-1400, 1300, v[28:56].shape, dtype=np.int16)
    v[56:80] = rng.choice(np.array([-BOUND, 0, BOUND], dtype=np.int16), size=v[56:80].shape)
    return v


def extremes():
    names = ("左", "躺", "立", "走")
    points = tuple(tuple(([0] * 7 + ax) * 3) for ax in ([BOUND] * 3, [-BOUND] * 3, [-BOUND, BOUND, 0]))
    return Teacher((), Anchors(names, (*points, tuple(([1] * 7 + [0] * 3) * 3))))


@pytest.mark.parametrize("prior", [Teacher(), foundation(), extremes()])
def test_exact_ballot(prior):
    x = cases()
    raw = [describe(row) for row in x]
    assert np.array_equal(describe_many(x), raw)
    pairs = tuple((str(i % 9), prior.values(v)) for i, v in enumerate(raw[:144]))
    r = Reader.build(prior, pairs)
    kernel = Glimpse(r)
    expected = [r.observe(v, i) for i, v in enumerate(raw)]
    plain = kernel.detail(x)
    assert np.array_equal(plain[:, CODES:], [e.code for e in expected])
    assert np.array_equal(
        plain[:, VOTES : VOTES + len(kernel.words)], [e.outcome.votes for e in expected]
    )
    assert np.all(plain[:, 4:6] == (1 << WIDTH) - 1)
    for mode in (DENSE, PATHS, EARLY, SQUARED, RANGE):
        a = kernel.detail(x, mode)
        assert kernel.names(x, mode) == [e.outcome.label for e in expected]
        assert np.array_equal(a[:, 0], plain[:, 0])
        assert np.all(a[:, 1] >= 5) and np.all(a[:, 1] <= 9)
        assert np.all(a[:, 2] <= a[:, 1] * 9)
        assert np.all(a[:, VOTES:CODES].sum(axis=1) == a[:, 1])
        if mode <= PATHS:
            assert np.array_equal(a[:, VOTES:CODES], plain[:, VOTES:CODES])
        else:
            assert np.all(a[:, VOTES:CODES] <= plain[:, VOTES:CODES])
        materialized = (a[:, 5, None] >> np.arange(WIDTH)) & 1
        assert np.all((a[:, 5] & ~a[:, 4]) == 0)
        assert np.array_equal(a[:, CODES:], materialized * plain[:, CODES:])


def test_exact_boundaries():
    x = cases()[:81]
    # The left child wins equality. Also test just below and just above the split.
    for base in (Teacher(), foundation(), extremes()):
        codes = np.array([base.values(describe(v)) for v in x])
        for col in range(WIDTH):
            lo = -BOUND if col % 10 >= 7 else 0
            hi = BOUND if col % 10 >= 7 else 69172
            for bound in {lo, hi, *[int(codes[28, col]) + d for d in (-1, 0, 1)]}:
                if not lo <= bound <= hi:
                    continue
                tree = Tree(0, (Branch(col, bound, -1, -2),))
                reader = Reader(base, (), Forest(("左", "右"), (tree,) * 9))
                k = Glimpse(reader)
                for mode in (SQUARED, RANGE):
                    assert np.array_equal(k.labels(x, mode), codes[:, col] > bound)


def test_ties_and_empty_model():
    x = cases()[:1]
    empty = Reader.build(Teacher())
    assert Glimpse(empty).names(x) == [None]

    def vote(w):
        f = Forest(("甲", "乙", "丙"), tuple(Tree(~int(k), ()) for k in w))
        return Glimpse(replace(empty, forest=f))

    for words, expected, stopped in [
        ("000011112", None, 9),
        ("000001111", "甲", 5),
        ("001122120", None, 9),
        ("211200212", "丙", 9),
    ]:
        v = vote(words)
        assert v.names(x, RANGE) == [expected]
        assert v.detail(x, RANGE)[0, 1] == stopped


def test_reject_bad_arrays_and_models():
    r = Reader.build(foundation())
    x = cases()[:3]
    kernel = Glimpse(r)
    for data in [x[::2], x[0], x[:0], x.astype(np.int32), x[:, :, :2], x[:, ::-1]]:
        with pytest.raises(ValueError):
            kernel.labels(data)
    for mode in (5, -1, False):
        with pytest.raises(ValueError):
            kernel.names(x, mode)
    x[-1, -1, -1, -1] = BOUND + 1
    with pytest.raises(ValueError):
        kernel.detail(x, RANGE)
    lib = library()
    for idx, value in ((0, 25), (1, 4), (2, 99999), (3, -35), (12, -1), (102, 0), (132, 33), (134, 0)):
        t = snapshot(r)
        t[idx] = value
        assert not lib.tfcd_glimpse_new(t.ctypes.data, t.size)
    assert not lib.tfcd_glimpse_new(None, 132)
