"""The issued bit cannot change the signed result when binary feedback is honest."""

import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_local_sign as c
import local_sign_scores as s

from tfcd.artifacts import fixture


@pytest.fixture(scope="module")
def versions():
    with TemporaryDirectory() as d:
        yield c.alternate(Path(d)), s.trial(Path(d))


@pytest.mark.parametrize("start,end", [(702, 708), (840, 844), (998, 1000)])
def test_reference_uses_integer_grid_and_separate_rounded_target(versions, start, end):
    _, lib = versions
    assert s.grid(lib, start, end) == c.enumerate_sign(start, end + 1)


def test_lattice_and_range():
    assert c.unscaled(0.7) == 0
    assert c.unscaled(math.nextafter(0.7, 1.0)) == 1
    assert c.unscaled(1.001) * 3 < c.UNIT <= c.unscaled(1.001) * 4
    for x in (math.nextafter(0.7, 0.0), math.nextafter(1.001, 2.0)):
        with pytest.raises(ValueError, match="lattice"):
            c.unscaled(x)


@pytest.mark.parametrize("i", range(8))
def test_compatibility_with_rewards_and_reissuance(versions, i):
    old, new = versions
    x = np.tile([0.0, 0.0, 0.0, 1.0], (680, 1))
    x[60:64] = [
        [0.705, 0.7092073039669008, 0.0, 0.0],
        [0.703, 0.7111898480715259, 0.0, 0.0],
        [0.702, 0.7121769443052759, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ]
    y = np.zeros(680, int)
    y[60] = 1
    m = fixture()[0][0]
    states = []
    for lib in (old, new):
        h = s.Host(lib, m, x, y)
        last = None
        for t in range(64):
            h.next(t, last, "timely")
            if 60 <= t < 63:
                assert lib.tfcd_history_after(h.addr[1], h.frame, t, i >> (t - 60) & 1) == 0
            last = h.frame[11]
        states.append((list(h.frame), h.state()))
    scores = x[60:63, 0].tolist()
    assert states[0][0][10] == c.old_pick([(w - 0.7) / 0.3 for w in scores], i, 1)
    a, b, d = map(c.unscaled, scores)
    assert a == b + d
    assert states[1][0][10] == 0
    assert states[0][0][:10] + states[0][0][11:] == states[1][0][:10] + states[1][0][11:]
    assert states[0][1] == states[1][1]


@pytest.mark.parametrize("truth", range(8))
def test_lone_vote_and_exact_cutoff(versions, truth):
    q = versions[1].tfcd_sign_grid
    assert q(0.7, 0.7, 0.7, truth) == 0
    assert q(math.nextafter(0.7, 1.0), 0.7, 0.7, truth) == (65535 if truth & 1 else 0)
    assert q(1.0, 1.0, 1.0, truth) >> 8 == 255 * int(truth.bit_count() > 1)


def test_rollover_sorted_physical_slots_and_close():
    x = np.tile([1.0, 0.0, 0.0, 0.0], (680, 1))
    idx, v = c.neighbors(x)
    assert idx[3].tolist() == [0, 1, 2]
    assert idx[25].tolist() == [24, 1, 2]
    assert idx[680].tolist() == [672, 673, 674]
    assert np.all(v[3:] == 1.0)


def test_changed_site_is_rejected():
    a, b = s.sources("native")
    with pytest.raises(ValueError, match="unique"):
        s.compare_source(a + a, b)
    with pytest.raises(ValueError, match="unique"):
        s.compare_source(a, b.replace("0.3;", "0.4;"))


def test_a_single_changed_issue_propagates_past_many_complete_rotations(versions):
    model = fixture()[0][0]
    x = np.tile([-1.0, 0.0, 0.0, 0.0], (680, 1))
    y = np.zeros(680, int)
    for t in range(60, 680, 24):
        x[t : t + 3] = [[13, 6, 4, 2], [5, 3, 1, 1], [1, 0, 0, 0]]
        y[t + 2] = 1
    for k, lib in enumerate(versions):
        seq = []
        for toggle in (0, 1):
            h = s.Host(lib, model, x, y)
            prior = None
            issued = []
            for t in range(680):
                h.next(t, prior, "timely" if t == 62 else "late")
                if t == 62:
                    action = h.frame[10] ^ toggle
                    assert lib.tfcd_history_after(h.addr[1], h.frame, t, action) == 0
                prior = h.frame[11]
                issued.append(prior)
            seq.append(np.array(issued))
        diff = np.flatnonzero(seq[0] != seq[1]).tolist()
        assert diff == ([62] if k else list(range(62, 680, 24)))
        assert [int(sum(r[60:] == y[60:])) for r in seq] == ([594, 595] if k else [607, 607])
