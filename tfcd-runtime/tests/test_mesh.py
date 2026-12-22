"""Sparse/dense equivalence on cyclic graphs, including changes of the graph itself."""

from fractions import Fraction

import numpy as np
import pytest

from tfcd.ink import BLANK, connections, inspect_ink, pooled, trace
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.mesh import EPSILON, SIZES, Mesh, envelope, neighbors
from tfcd.regions import LIMIT, kernel

SIGNAL = (1.0, 2.0, 3.0, 4.0)


def test_envelope_and_local_solves():
    e = envelope()
    assert 0 < e.weighted < 1
    assert e.local * Fraction(65, 64) == e.reduced <= LIMIT
    m = Mesh(8, links=bytes(64))
    patterns = np.random.default_rng(120).uniform(-4, 4, (64, 4))
    m.step({i: tuple(x) for i, x in enumerate(patterns.tolist())})
    y = m.motors()
    pos = np.arange(64)
    for typ in range(4):
        idx = (pos % 2 + 2 * ((pos // 8) % 2)) == typ
        result = kernel(typ, Fraction()).solve(patterns[idx])
        assert float(np.abs(result.voltage[:, 64:] - y[idx]).max()) <= 3e-9
    assert m.residual() <= EPSILON + 1e-12


@pytest.mark.parametrize("side", SIZES)
def test_sparse_full_change_and_rewire(side):
    n = side * side
    rng = np.random.default_rng(side + 338)
    allowed = neighbors(side)
    initial = bytes(allowed & rng.integers(0, 16, n, dtype=np.uint8))
    local = Mesh(side, links=initial)
    whole = Mesh(side, links=initial, dense=True)
    for t in range(11):
        edits = rng.choice(n, n if t == 0 else 1 + (t % 6), replace=False)
        points = {int(i): tuple(rng.uniform(-4, 4, 4).tolist()) for i in edits}
        masks = {
            int(i): int(allowed[i]) & int(rng.integers(0, 16)) for i in rng.choice(n, 5, replace=False)
        }
        a = local.step(points, masks)
        b = whole.step(points, masks)
        assert (a.writes, a.rounds) == (b.writes, b.rounds)
        assert a.evaluations <= b.evaluations == b.rounds * n
        assert local.motors().tobytes() == whole.motors().tobytes()
        assert local.links == whole.links
        assert local.residual() <= EPSILON + 1e-12


def test_directed_link_activation_removal_and_no_wrap():
    m = Mesh(4, links=bytes(16))
    # 5 feeds 4. The source has no incoming edge.
    m.step({}, {4: 2})
    m.step({5: SIGNAL})
    v = m.motors()
    assert np.all(np.linalg.norm(v[[4, 5]], axis=1) > 1e-6)
    assert np.count_nonzero(v) == 4
    m.step({}, {4: 0})
    assert np.linalg.norm(m.motors()[4]) <= 3e-9
    assert m.residual() <= EPSILON + 1e-12
    m.step({4: SIGNAL, 5: BLANK}, {4: 2})
    assert np.linalg.norm(m.motors()[5]) <= 3e-9
    # Neither a wrap nor adjacency across two independent strokes is evidence.
    links = connections(4, [[(3, SIGNAL), (4, SIGNAL), (5, SIGNAL)], [(6, SIGNAL)]])
    assert links == bytes([0, 0, 0, 0, 2, 1] + [0] * 10)
    assert sum(x.bit_count() for x in neighbors(32).tolist()) == 3968


def test_no_unsafe_commit_or_shared_mutations():
    m = Mesh(4)
    assert m.step({}).evaluations == 0
    m.step({2: SIGNAL})
    before = m.motors()
    copy = m.motors()
    copy.fill(89.0)
    for args in [
        ({-1: SIGNAL}, {}),
        ({0: (0.0,)}, {}),
        ({0: (1.0, 2.0, float("nan"), 3.0)}, {}),
        ({0: (1.0, 2.0, 3.0, 4.01)}, {}),
        ({True: SIGNAL}, {}),
        ({0: SIGNAL}, {0: 1}),
        ({0: SIGNAL}, {12: 8}),
        ({1: SIGNAL}, {15: 2}),
        ({}, {1: 16}),
        ({}, {1: True}),
    ]:
        with pytest.raises(ValueError):
            m.step(*args)
        assert np.array_equal(m.motors(), before)
    with pytest.raises(ValueError):
        Mesh(7)
    with pytest.raises(ValueError):
        Mesh(4, links=bytes(15))
    with pytest.raises(ValueError):
        Mesh(4, links=bytes([15] * 16))
    assert m.residual() <= EPSILON + 1e-12


def test_inspection_is_passive_and_follows_pen(tmp_path):
    line = [[0, 0], [16, 0], [32, 0], [32, 8], [32, 16]]
    root = tmp_path / "draw"
    initialize(root)
    with journal(root) as owner:
        a = Lab(owner, 200)
        a.train("track")
        plan = a.reply("如果 右")
        initial = owner.current
        req = {"action": "mesh", "mode": "trace", "line": line}
        data = a.apply(req)["mesh"]
        assert not data["physical_authority"]
        assert [f["edges"] for f in data["frames"]] == [0, 2, 4, 6, 8]
        assert data["frames"][-1]["total"] < data["frames"][-1]["full"]
        assert data["residual"] <= EPSILON + 1e-12
        assert owner.current == initial
        with pytest.raises(ValueError):
            a.apply(req | {"teach": "move"})
        assert a.walk(plan["trial"], "")["kind"] == "walk"
    assert all(len(f["activity"]) <= 1 for f in inspect_ink(line, "none")["frames"])
    assert inspect_ink(line, "full")["frames"][-1]["edges"] == 3968


def test_bounded_inspection():
    for line in ([], [[0, 1]] * 257, [[0, 0], [481, 1]], [[False, 1], [1, 1]], [[0, 0], [4, 217]]):
        with pytest.raises(ValueError):
            inspect_ink(line, "full")
    with pytest.raises(ValueError):
        inspect_ink([[0, 1], [1, 1]], "custom")
    with pytest.raises(ValueError):
        trace([[0, 63], [0, 64]], 32)
    with pytest.raises(ValueError):
        pooled(np.zeros((1024, 2)), 32)
    x = np.zeros((1024, 2))
    x[0, 0] = 1
    assert pooled(x, 32).shape == (512,)
