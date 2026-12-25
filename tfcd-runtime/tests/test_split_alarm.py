"""Finite stopping, exact short prefixes, matched shifts and report corruption."""

import hashlib
import json
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_split_alarm as other
import split_alarm_scores as study


def check_mass(rates, depth=10):
    # Alternating groups are fixed before any report. Stop counting after a first hit.
    at = [Fraction() for _ in range(depth + 1)]

    def descend(seq, groups, mass):
        if len(seq) > 1 and study.exact(groups, seq) >= 20:
            at[len(seq)] += mass
            return
        if len(seq) == depth:
            return
        group = len(seq) % 2
        p = rates[group]
        descend((*seq, 0), (*groups, group), mass * (1 - p))
        descend((*seq, 1), (*groups, group), mass * p)

    descend((), (), Fraction(1))
    return at


@pytest.mark.parametrize(
    ("p", "q", "nine", "ten"),
    [
        (Fraction(1, 2), Fraction(1, 2), Fraction(1, 64), Fraction(1, 256)),
        (Fraction(1, 4), Fraction(3, 4), Fraction(81, 16384), Fraction(81, 65536)),
        (Fraction(), Fraction(1), Fraction(), Fraction()),
    ],
)
def test_exact_stopping_mass(p, q, nine, ten):
    mass = check_mass((p, q))
    assert mass == [Fraction()] * 9 + [nine, ten]
    assert sum(mass) * 20 <= 9


@pytest.mark.parametrize("length", range(2, 7))
@pytest.mark.parametrize("parity", [0, 1, 2])
def test_every_prefix_every_flip_matches_rationals(length, parity):
    for word in product(range(2), repeat=length):
        y = np.asarray(word, dtype="u1")
        c = (np.arange(length) % 2).astype("u1") if parity == 0 else y * 0
        if parity == 2:
            c[1:] = y[:-1]
        raw = study.raw(c, y)
        for j in range(length + 1):
            f = y.copy()
            if j < length:
                f[j] ^= 1
            for n in range(length):
                exact = other.integer(c[:n], f[:n])
                assert study.exact(c[:n], f[:n]) == exact
                assert raw[n, j] == pytest.approx(float(exact), rel=1e-11, abs=1e-12)
        assert np.array_equal(study.first(c, y), other.timing(c, y))


@pytest.mark.parametrize("n", [2, 3, 12, 24, 60, 100, 119, 120])
@pytest.mark.parametrize("pattern", range(4))
def test_clocks_include_all_single_reports_but_exclude_current(n, pattern):
    rng = np.random.default_rng(n * 16 + pattern)
    c = rng.integers(2, size=n, dtype="u1")
    y = rng.integers(2, size=n, dtype="u1")
    if pattern == 1:
        y = c.copy()
    if pattern == 2:
        y = c ^ (np.arange(n) >= n // 2)
    if pattern == 3:
        c[:] = 0
    a = study.first(c, y)
    assert a.shape == (3, n + 1)
    assert np.array_equal(a, other.timing(c, y))
    assert np.array_equal(a, study.first(c ^ 1, y ^ 1))
    assert np.array_equal(a, study.first(c, y ^ 1))
    assert np.array_equal(a[:, -1], a[:, -2])
    assert (a[0] >= a[1]).all() and (a[1] >= a[2]).all()
    before = study.raw(c, y)
    y[n // 2 :] ^= 1
    c[n // 2 :] ^= 1
    assert np.allclose(before[: n // 2 + 1], study.raw(c, y)[: n // 2 + 1], rtol=1e-12, atol=0)
    y[-1] ^= 1
    c[-1] ^= 1
    assert np.array_equal(study.first(c, y), other.timing(c, y))


def test_only_changing_the_mix_can_trigger_a_label_alarm():
    y = np.repeat(np.arange(2, dtype="u1"), 60)
    blocks = study.timings(y, y)
    assert (blocks[:6] == 120).all()
    assert (blocks[6, -1], blocks[6].min(), blocks[6].max()) == (63, 62, 66)
    flip = study.timings(y, y * 0)
    assert all(np.array_equal(flip[j], blocks[6 + j % 3]) for j in range(9))


@pytest.mark.parametrize(("n", "bad"), [(1, 0), (121, 0), (2, 2), (2, -1)])
def test_reject_bad_report_or_group(n, bad):
    y = np.zeros(n, dtype=int)
    x = y.copy()
    x[-1] = bad
    with pytest.raises(RuntimeError, match="binary"):
        study.raw(y, x)
    with pytest.raises(RuntimeError, match="binary"):
        study.raw(x, y)


@pytest.mark.parametrize(
    ("first", "last", "ok"), [(60, 62, False), (61, 102, True), (61, 103, False), (61, 120, False)]
)
def test_cut_must_be_in_the_past(first, last, ok):
    row = [120, 60] + [120, 120, 61, 119, first, last] * 9
    info = study.describe([row])
    assert info == other.aggregate([row])
    assert info[study.MAIN]["always_timely"] == int(ok)


@pytest.mark.parametrize("cut", [40, 56, 71, 77])
def test_ledger_and_extremes(cut):
    y = np.random.default_rng(cut).integers(2, size=120, dtype="u1")
    a, b = hashlib.sha256(), hashlib.sha256()
    c = y.copy()
    row = study.inspect(y, c, cut, a)
    assert row == other.observe(y, c, cut, b)
    assert a.digest() == b.digest()
    assert np.array_equal(y, c)


def test_group_success_does_not_imply_action_success():
    report = json.loads((study.ROOT / "research/evidence/split-alarm.json").read_bytes())
    assert report["protocol"] == study.PLAN and report["methods"] == list(other.METHODS)
    for label, items in report["panels"].items():
        for panel in items:
            assert len(panel["rows"]) == 80
            assert panel["summary"] == other.aggregate(panel["rows"])
            assert panel["passed"] == (label == "har")
            for choices in panel["actions"][study.MAIN].values():
                assert not choices["A"]["change"]["passed"]
            if label == "phone":
                assert panel["summary"][study.MAIN]["always_timely"] == 0
    for device in report["individuals"].values():
        assert device["original"]["summary"][study.MAIN]["fixed"] >= 6
        assert device["shuffled"]["summary"][study.MAIN]["fixed"] == 0
