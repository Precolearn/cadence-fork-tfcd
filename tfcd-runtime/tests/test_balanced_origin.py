"""Check dose matching, negative controls, disjointness and the cost of the extra floor."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import balanced_origin_draw as sampler
import balanced_origin_scores as study
import check_balanced_origin as verify


def data():
    result = []
    for ids in (np.arange(1, 22), np.arange(22, 31)):
        people = np.repeat(ids, 88)
        labels = np.tile(np.repeat([0, 1], 44), len(ids))
        result.append((np.zeros((len(people), 4)), labels, people))
    return result


@pytest.mark.parametrize("fold", range(14))
def test_minimal_supply_without_repeat_or_neighbour_leakage(fold):
    arrays = data()
    packets = verify.streams(arrays, fold)
    for k, (ix, rows, cuts) in enumerate(packets):
        stream, held, dates = sampler.draw(arrays, fold, k)
        assert dates == cuts and np.array_equal(ix, stream)
        for key in held:
            assert np.array_equal(rows[key], held[key])


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_detect_misplaced_reserve(offset):
    arrays = data()
    ix, d, _ = sampler.draw(arrays, 0, 0)
    d["U"][7] = ix[-1] + offset
    with pytest.raises(ValueError, match="adjacent"):
        verify.aligned(arrays[0], ix, d["U"])


def test_permutation_means_apply_to_scores_but_not_classification():
    arrays = data()
    _, sample, _ = sampler.draw(arrays, 0, 0)
    rows = sample["E"]
    v, p = [part[rows] for part in arrays[1][1:]]
    x = np.random.default_rng(97).normal(size=(48, 4))

    def coef(b):
        return study.hard.ridge_fit(x, np.r_[v, b])

    fixed = study.transform(v, p, "W", 1)
    mean = study.transform(v, p, "M", 1)
    center = study.transform(v, p, "Z", 1)
    assert (v != fixed).sum() == 18 and (2 * fixed - 1) @ (2 * v - 1) == -12
    rotations = []
    for offset in range(6):
        b = v.copy()
        for person in np.unique(p):
            b[p == person] = np.roll(v[p == person], offset)
        rotations.append(coef(b))
    np.testing.assert_allclose(np.mean(rotations, axis=0), coef(mean), atol=1e-14)
    np.testing.assert_allclose((coef(v) + coef(1 - v)) / 2, coef(center), atol=1e-14)
    # The intercept is unpenalised. A fitted value tied at 1/2 votes one.
    small = np.array([[-1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    z = np.array([1.0, 0.0, 0.0, 0.0, 1.0])
    vals = [z @ study.hard.ridge_fit(small, labels) for labels in ([0, 1], [1, 0], [0.5, 0.5])]
    assert vals[0] > 0.5 > vals[1] and vals[2] == 0.5
    assert (vals[2] >= 0.5) != np.mean(np.array(vals[:2]) >= 0.5)


def test_cap_suffix_matches_first_passage_for_interleaved_people():
    for labels in itertools.product(range(2), repeat=8):
        people = np.tile([41, 42], 4)
        r = np.zeros(8, int)
        a = np.ones(8, int)
        y = np.array(labels)
        c, cost = verify.cap_replay(a, r, y, people)

        def prefix(bits):
            return [0] * 84 + bits.tolist() + [0] * (596 - len(bits))

        assert study.cap_cost(prefix(a), prefix(c), prefix(r), prefix(y), prefix(people)) == cost
        assert cost[1] == (a == y).sum() - (c == y).sum() == cost[2] + cost[3]
        for who in np.unique(people):
            j = people == who
            assert np.cumsum(((c == y).astype(int) - (r == y).astype(int))[j]).min() >= -1


def test_raw_gain_without_specific_label_gain_fails():
    arms = {s + "/" + m: [0] * 12 for s in "UDE" for m in study.MODES}
    arms["E/RP"][:3] = [10, 5, 1]
    arms["E/RP"][10] = 1
    rows = [dict(scores=[10, 15, 12], arms=arms) for _ in range(9)]
    assert study.grade(rows)["passed"]
    arms["E/G"][0] = 8
    arms["U/RP"][0] = 2
    a = study.grade(rows)
    assert a == verify.summary(rows)
    assert a["basic"] and not a["passed"] and a["credit"]["E"] == a["credit"]["U"]


def test_never_use_a_missing_or_repeated_receipt():
    class Pair:
        who = [42] * 685
        ref = [0] * 685
        pending = 1

        def choose(self, t, d, h):
            return 1

        def receive(self, t, ok):
            self.correct = ok

    p = Pair()
    guard = study.Guarded(p)
    with pytest.raises(RuntimeError):
        guard.receive(83, 0)
    assert guard.choose(84, 0, 1) == 1
    with pytest.raises(RuntimeError):
        guard.choose(85, 0, 1)
    with pytest.raises(RuntimeError):
        guard.receive(85, 0)
    guard.receive(84, 0)
    assert guard.choose(85, 0, 1) == 0
    guard.receive(85, 0)
    assert p.correct and guard.diff[42] == -1
    with pytest.raises(RuntimeError):
        guard.receive(85, 1)
