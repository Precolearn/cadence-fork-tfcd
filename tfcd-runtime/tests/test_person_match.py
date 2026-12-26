"""Small blinded histories, negative controls and independent tallies."""

import hashlib
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_person_match as audit
import person_match_scores as exp


@pytest.mark.parametrize("n", [2, 3, 5, 21])
def test_rotation_coverage_and_identity_renaming(n):
    rng = np.random.default_rng(71)
    who = rng.integers(0, n, size=310)
    gains = rng.integers(-1, 2, size=(310, 5))
    gains[:, 0] = 0
    scores, choices = exp.candidates(who, gains, n)
    for i, own in enumerate(choices[0]):
        assert sorted(choices[4 : 4 + n - 1, i]) == sorted(np.delete(choices[0], i))
        assert scores[i, own] == max(scores[i])
    perm = rng.permutation(n)
    _, other = exp.candidates(perm[who], gains, n)
    assert np.array_equal(other[:4, perm], choices[:4])
    assert np.array_equal(other[-9:, perm], choices[-9:])


@pytest.mark.parametrize("s", range(10))
def test_local_shuffle_does_not_move_exposure_or_future(s):
    ids = np.arange(620) % 21
    dest = exp.rotate(ids, s)
    assert list(dest) == audit.block(list(ids), s)
    assert np.array_equal(np.sort(dest.reshape(-1, 10)), np.sort(ids.reshape(-1, 10)))
    assert np.array_equal(dest[:310], exp.rotate(ids[:310], s))


@pytest.mark.parametrize("n", range(1, 7))
def test_floor_on_every_binary_trace(n):
    for row in product((-1, 0, 1), repeat=n):
        offers = np.column_stack((np.zeros(n, dtype=int), row))
        choices = np.array([[1]])
        score = exp.apply(
            np.zeros(n, dtype=int), offers, choices, np.zeros((1, 2), int), hashlib.sha256()
        )[0]
        net = paid = 0
        for x in row:
            if x and net >= 0:
                net += x
                paid += 1
            assert net >= -1
        assert list(score[:3]) == [net, sum(row), paid]


def test_empty_history_and_ties_are_local():
    a = np.array([[0, 0, 0], [0, 1, 1], [0, 2, 3], [0, 0, -1]])
    assert list(exp.choose(a)) == [0, 1, 2, 0]
    assert list(exp.choose(a, 3)) == [0, 0, 2, 0]
    x = np.zeros((10, 3), int)
    x[:, 1] = 1
    _, options = exp.candidates(np.zeros(10, int), x, 2)
    assert options[0].tolist() == [1, 0]


def test_clairvoyant_floor_may_recover_after_minus_one():
    rows = np.array([[0, -1], [0, 1], [0, 1]])
    users = np.zeros(3, int)
    assert exp.possible(users, rows, 1) == 1
    result = exp.apply(users, rows, np.array([[1]]), np.zeros((1, 2), int), hashlib.sha256())
    assert result[0, 0] == -1


@pytest.mark.parametrize("sign", [-1, 0, 1])
def test_implant_personal_advantage_then_reverse_future(sign):
    users = np.tile([0, 1], 5)
    before = np.array([[0, 1, 0], [0, 0, 1]] * 5)
    after = before * sign
    chart, assign = exp.candidates(users, before, 2)
    initial = assign.copy()
    result = exp.apply(users, after, assign, chart, hashlib.sha256())
    assert np.array_equal(initial, assign)
    assert list(assign[0]) == [1, 2] and list(assign[4]) == [2, 1]
    assert result[0, 0] == {-1: -2, 0: 0, 1: 10}[sign]
    assert result[4, 0] == 0


def test_counterfeit_history_must_not_debit_counterfeit_people():
    ids = [1, 3, 1, 3]
    receipt, counters = audit.execute(ids, "0101", ["0000", "1111"], {1: 1, 3: 1})
    assert list(receipt) == [0, 2, 1, 2]
    assert counters == [1, 0, 3, 2, 1, 1, 2]


@pytest.mark.parametrize("i", range(6))
def test_gate_never_uses_knn_alone(i):
    test = [2, 3, 4, 2] + [1] * 20 + [0] * 9
    h, k = 100, 102
    if i == 1:
        k += 1
    if i == 2:
        test[3] += 1
    if i == 3:
        test[4:24] = [2] * 20
    if i == 4:
        test[24:] = [2] * 9
    if i == 5:
        h, k, test[0], test[3] = 102, 100, -1, -2
    assert exp.accept(h, k, test) == (i == 0)


@pytest.mark.parametrize("seed", range(6))
def test_substitution_checker_agrees_even_with_missing_people(seed):
    g = np.random.default_rng(seed)

    def bits():
        return "".join(map(str, g.integers(0, 2, 680)))

    row = dict(
        truth=bits(),
        knn=bits(),
        owners=g.choice([1, 3, 8, 30], 680).tolist(),
        paths=dict(native=dict(home=bits(), default=bits(), banks=[bits() for _ in range(8)])),
    )
    a, b = hashlib.sha256(), hashlib.sha256()
    counts, v = exp.analyze(row, "native", a)
    other, w, _ = audit.audit(row, "native", b)
    assert counts.tolist() == other and v.tolist() == w and a.digest() == b.digest()
