"""Adversarial cases for obligatory votes, recovery windows and exact cosine ranking."""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_read_support as exact
import read_support as study

from tfcd.artifacts import DATA


def test_all_subsets_and_best_removal():
    grid = [0, 19, 21, 22, 23, 41, 42, 60, 61]
    for n in range(len(grid) + 1):
        for parts in combinations(grid, n):
            xs = list(parts)
            info = study.report(xs)
            assert info == exact.bound(xs)
            for k in range(n + 1):
                if any(
                    all(sum(a <= v < a + 20 for v in keep) <= 1 for a in range(22, 43))
                    for keep in combinations(xs, n - k)
                ):
                    assert info["repairs"] == k
                    break


@pytest.mark.parametrize("xs", [[62], [-1], [3, 3], [2, 1]])
def test_invalid_indices(xs):
    with pytest.raises(ValueError, match="offsets"):
        study.report(xs)


def test_endpoints_do_not_protect_middle():
    info = study.report([41, 42])
    assert info["witness"] == [23, 41, 42] and info["first_possible"]
    assert not study.report([22, 42])["required_blocked"]


def test_strict_support_and_empty_credit():
    u = np.array([[0.7, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]] + [[1.0, 0.0, 0.0, 0.0]] * 5)
    paid = np.ones(7, dtype=bool)
    assert study.pool(u, paid, 5) == []
    u[0, 0] = np.nextafter(0.7, 1.0)
    assert study.pool(u, paid, 5) == [0]
    assert study.pool(u, paid, 6) == [0, 1]


def test_exact_ranking_is_stable_and_scale_invariant():
    v = [(1.0, 0.0), (1.0, 2.0**-40), (1.0, 2.0**-41), (-1.0, 0.0), (4.0, 2.0**-39), (0.0, 1.0)]
    x = [exact.integral(p) for p in v]
    n = list(map(exact.squared, x))
    assert exact.order(x, n, 0, [1, 4, 3, 2, 5]) == [4, 2, 1]
    assert exact.order(x, n, 0, [1, 2, 3, 4, 5]) == [2, 4, 1]


def test_full_integer_reconstruction_and_corruptions():
    raw = (DATA / "inputs.bin").read_bytes()
    doc = study.score()
    assert exact.verify_exact(raw, doc) == dict(records=2130, max_age=100, causes_42=[419, 471, 108, 230])
    assert [doc["totals"][k]["sustained_limit"] for k in study.FIELDS] == [0, 18, 80]
    assert [doc["totals"][k]["repairs"] for k in study.FIELDS] == [565, 155, 0]
    assert len(exact.claims(doc)) == 382
    with pytest.raises(ValueError, match="inputs"):
        exact.verify_exact(raw[:-8], doc)
    corrupt = bytearray(raw)
    corrupt[680 * 32] ^= 1
    with pytest.raises(ValueError, match="orientation"):
        exact.verify_exact(corrupt, doc)
    doc["rows"][0]["three"]["witness"][2] += 1
    with pytest.raises(ValueError, match="witness"):
        exact.verify_exact(raw, doc)


def test_no_substitution_of_prior_baseline():
    with pytest.raises(ValueError, match="changed reference"):
        study.locked("clock-transfer", "0" * 64)
