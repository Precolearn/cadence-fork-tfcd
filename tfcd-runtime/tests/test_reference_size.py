"""Reference origin, numeric ties, causal offers and the two sorts of withheld actions."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_reference_size as c
import reference_size_scores as s


@pytest.mark.parametrize("seed", range(6))
def test_earlier_fits_do_not_depend_on_subsequent_labels(seed):
    rng = np.random.default_rng(seed)

    def group():
        return rng.normal(size=(420, 4)), rng.integers(2, size=420)

    a, b = group(), group()
    before = s.references(a, b)
    other = c.refits(a, b)
    assert set(before) == set(c.NAMES) == set(other)
    for k, t in other.items():
        assert before[k] == t.tolist()
    a[1][384:] ^= 1
    b[1][24:] ^= 1
    assert s.references(a, b) == before
    a[0][24:] *= -1
    a[1][24:] ^= 1
    b[0][80:] *= -1
    after = s.references(a, b)
    for k in ("other24", "pair", "local", "average"):
        assert after[k][:56] == before[k][:56]


def test_adding_labels_is_not_averaging_votes():
    x = np.zeros((390, 4))
    y = np.arange(390) % 2
    fit = s.references((x, y), (x, y))
    assert all(all(bits) for bits in fit.values())
    # Sender and receiver each have unvarying but opposite labels.
    fit = s.references((x, np.ones(390, int)), (x, np.zeros(390, int)))
    assert all(fit["pair"]) and all(fit["average"])
    assert not any(fit["local"])
    assert all(fit["other48"])
    rng = np.random.default_rng(7)
    mix = s.references(*((rng.normal(size=(390, 4)), rng.integers(2, size=390)) for _ in range(2)))
    assert mix["pair"] != mix["average"]


@pytest.mark.parametrize("n", range(1, 7))
def test_decomposition_exhaustive(n):
    h = np.zeros(n, int)
    for choices in product((-1, 0, 1), repeat=n):
        y = np.array(choices) > 0
        offer = np.abs(choices)
        who = np.arange(n) % 2
        for armed in (False, True):
            take = s.evaluate(offer, h, y, who, armed)
            stats = s.decompose(offer, h, y, who, offer, take, armed)
            credit, counts = c.budget(offer, y, who, h, offer, armed)
            assert counts == stats
            assert abs(credit).tolist() == list(map(int, take))
            assert stats[2] - stats[6] + stats[7] == int(credit.sum())
            assert stats[4] + stats[5] == sum(credit[who == v].sum() < 0 for v in set(who))


@pytest.mark.parametrize("seed", range(6))
def test_cut_uses_last_receipt_and_no_later_one(seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(2, size=174)
    y = a.copy()
    y[36:68] ^= 1
    who = rng.integers(5, size=len(a))
    h = rng.integers(2, size=len(a))

    def choices(z):
        on, _, ticks, _ = s.monitor(a.tolist(), z.tolist(), 8)
        assert on
        out = s.cut(a.tolist(), h.tolist(), who.tolist(), z.tolist(), ticks)
        assert out == c.proposal(a, z, h, who, ticks).tolist()
        return out

    original = choices(y)
    for j in (36, 42, 43, 44, 64, 65, 107, 108, 109, 173):
        flip = y.copy()
        flip[j:] ^= 1
        assert choices(flip)[: j - 35] == original[: j - 35]
