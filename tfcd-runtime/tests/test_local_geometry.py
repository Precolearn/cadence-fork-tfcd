"""Counterfactual votes must share storage, queries and causal boundaries."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_local_geometry as audit
import local_geometry_scores as study
from applicability_models import Neighbors


@pytest.mark.parametrize("changed", range(16))
def test_all_twenty_paths_telescope_after_a_single_vote(changed):
    data = [0] * 16
    data[changed] = 1
    stats = study.margins(data)
    assert stats == audit.paths(data)
    assert sum(row[0] for row in stats) == 20 * (data[-1] - data[0])
    assert len({tuple(x) for x in study.routes()}) == 20


def test_each_move_alone_gets_its_score_on_all_twenty_routes():
    for col in range(5):
        counts = [
            (int(n == 48), int(k == 5), int(m >= 1), int(m >= 2), int(m == 3))[col]
            for n, k, m in study.DIMS
        ]
        assert study.margins(counts) == [[20, 1, 1] if k == col else [0, 0, 0] for k in range(5)]


@pytest.mark.parametrize("seed", [5, 12, 61])
def test_holdout_and_stream_ties_are_ordered_and_never_update_queries(seed):
    rng = np.random.default_rng(seed)
    x = np.array(list(product((1.0, -1.0), repeat=4)))
    x = x[rng.integers(len(x), size=124)]
    y = rng.integers(0, 2, size=len(x), dtype=int)
    q = x[:27]
    rule = (np.arange(len(x)) >= 55).astype(int)
    a, b, c = study.bits(x, y, q, rule)
    other, stale, ties = audit.geometry(x, y, q, rule)
    assert np.array_equal(a, other)
    assert np.array_equal(b, stale)
    assert c == ties and sum(c) > 0
    original = Neighbors(48)
    for j, row in enumerate(x):
        v = original.predict(row)
        assert v == a[-1, j]
        original.learn(row, v, v == y[j])
    assert [original.predict(row) for row in q] == a[-1, len(x) :].tolist()
    for time in (1, 23, 24, 47, 48, 56, 108):
        p = study.bits(x[:time], y[:time], x[time : time + 1], rule[:time])[0]
        assert np.array_equal(a[:, : time + 1], p)
    rearranged = study.bits(x, y, q[::-1], rule)[0]
    assert np.array_equal(a[:, len(x) :][:, ::-1], rearranged[:, len(x) :])


def test_cut_happens_before_its_first_prediction_and_phase_is_only_for_the_report():
    phase, m = study.sections(True)
    assert [int(v.sum()) for v in m] == [80, 112, 428]
    assert np.array_equal(sum(v.astype(int) for v in m), np.arange(680) >= 60)
    for t in (160, 300, 420, 560):
        assert m[0][t] and m[0][t + 19] and m[1][t + 20] and m[1][t + 47] and m[2][t + 48]
    rng = np.random.default_rng(3)
    x = rng.normal(size=(680, 4))
    y = rng.integers(2, size=680)
    a, b, _ = study.bits(x, y, x[:5], phase)
    c, d, _ = study.bits(x, y, x[:5], np.zeros_like(phase))
    assert np.array_equal(a, c) and not d.any()
    assert b[:, 160].any() and not b[:, 208].any() and not b[:8, 184].any()


def test_norm_is_lost_before_the_cosine_vote():
    x = np.array([[1.0, 0, 0, 0]] * 3 + [[8.0, 0, 0, 0]] * 3)
    # Identical directions let all three old examples win the physical tie.
    y = np.array([1, 1, 1, 0, 0, 0])
    a, _, _ = study.bits(x, y, x[[3]], np.zeros(6, int))
    assert a[0, -1] == 1 and a[2, -1] == 0 and a[3, -1] == 0
    x[:3, 1] = 0.1
    y = y[::-1]
    b, _, _ = study.bits(x, y, x[[3]], np.zeros(6, int))
    assert b[0, -1] == b[3, -1] == 1


@pytest.mark.parametrize("bad", [0, np.nan, np.inf])
def test_bad_vectors_do_not_become_silent_no_votes(bad):
    with pytest.raises((ValueError, RuntimeError)):
        study.units(np.full((5, 4), bad))


def test_old_votes_in_the_larger_ring_can_help_or_hurt():
    truth = np.zeros((16, 4), bool)
    old = np.zeros_like(truth)
    truth[0] = [False, True, False, True]
    truth[8] = [True, False, True, False]
    old[8] = [True, True, False, True]
    assert study.relative(truth, old)[0] == [2, 2, 0, 3, 1, 2]
