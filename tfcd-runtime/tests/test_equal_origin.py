"""Disjoint donors can help or hurt. Exercise timing, eligibility, and person-specific controls."""

import hashlib
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_equal_origin as verify
import equal_origin_scores as s

from tfcd.artifacts import fixture


@pytest.mark.parametrize("mixed", range(9))
def test_orbit_and_immutability(mixed):
    who = np.arange(24) // 3
    v = (who % 2).astype(int)
    v[: 3 * mixed : 3] ^= 1
    original = v.copy()
    (g, w, m), diag = s.negatives(31, 1, v, who)
    assert np.array_equal(v, original)
    assert g.sum() == v.sum() and diag[:2] == [24 - 3 * mixed, 3**mixed]
    assert diag[3] <= 2 * mixed and diag[3] % 2 == diag[2] % 2 == 0
    for j in range(8):
        i = who == j
        assert w[i].sum() == v[i].sum()
        assert np.allclose(m[i], np.mean(v[i]))
    if mixed == 0:
        assert np.array_equal(w, v) and np.array_equal(m, v)


@pytest.mark.parametrize("ones", [1, 6, 12, 17, 24])
def test_single_owner_orbit(ones):
    y = (np.arange(24) < ones).astype(int)
    (g, w, _), diag = s.negatives(17, 0, y, [8] * 24)
    assert diag[1] == math.comb(24, ones)
    assert diag[2:] == [sum(g != y), sum(w != y)]


def test_duplicate_only_changes_penalty():
    _, x, y = fixture()
    x, y = x[0, :48], y[0, :48]
    b = s.fitting("D", x, y, None, None)
    assert np.allclose(b, s.hard.ridge_fit(x[:24], y[:24], lam=0.5))
    assert not np.allclose(b, s.fitting("L", x, y, None, None))


@pytest.mark.parametrize("key", list(s.ARMS))
def test_own_clock_and_future_features(key):
    _, x, y = fixture()
    ids = np.arange(680) % 7
    changed = x[0].copy()
    changed[85:] *= -1
    z = []
    for data in (x[0], changed):
        p = s.Delayed(key, data, ids, x[1, :24], y[1, :24])
        actions = []
        for t in range(85):
            if t:
                p.receive(t - 1, int(actions[-1] == y[0, t - 1]))
            a = p.choose(t, 1, 0)
            actions.append(0 if t < 2 else a)
            if t < 48:
                assert p.beta is None
            if t < 84:
                assert a == 1
        assert p.truth == y[0, :48].tolist() and len(p.advice) == 37
        z.append((p.advice, actions))
    assert z[0] == z[1]


def test_settle_before_fitting():
    p = s.Delayed("R", None, None, None, None)
    with pytest.raises(RuntimeError, match="unsettled"):
        p.choose(48, 1, 0)
    with pytest.raises(RuntimeError, match="receipt"):
        p.receive(0, 0)


def test_pair_floor_does_not_transfer():
    ids = [1] * 680
    truth = [1] * 680
    mask = [False] * 680
    h = [0] * 680
    z = h.copy()
    z[84:90] = [1] * 6

    def compare(a, b):
        return s.costs(a, b, truth, ids, mask, mask, [160, 300, 420, 560])

    assert compare(h, h)["floor"] == compare(z, h)["floor"] == 0
    assert compare(h, z)["floor"] == 6


def test_bad_comparator_not_a_transfer():
    def row(n):
        return dict(moves=5, net=n, change=0, stable=n, after=0, during=0, floor=0)

    arms = {k: row(2) for k in s.ARMS}
    pairs = {k: row(1) for k in s.COMPARE}
    pairs["PR"] = row(-1)
    assert s.decide(arms, pairs, 0, 1) == (False, False)
    assert pairs["PG"]["better"]
    pairs["PR"] = row(1)
    pairs["PM"]["during"] = -1
    assert s.decide(arms, pairs, 0, 1) == (True, False)
    pairs["PM"]["during"] = 0
    assert s.decide(arms, pairs, 0, 3) == (False, False)
    assert s.decide(arms, pairs, 0, 2) == (True, True)


def test_pre_and_post_seal_same_transactions():
    models, x, y = fixture()
    ids = np.arange(680) % 6
    sides = [(x[i], y[i].astype(int), ids + i * 6, np.unique(ids) + i * 6) for i in range(2)]
    cuts = [160, 300, 420, 560]
    with TemporaryDirectory() as tmp:
        la = s.library(Path(tmp))
        lb = verify.alternate(Path(tmp))
        out = s.panel(la, models[:1], [(sides, cuts)], 0, "minor", 37)
        assert out == verify.reconstruct(lb, models[:1], [(cuts, sides)], 0, "minor", 37)
        assert out["trace"] != hashlib.sha256().hexdigest()
