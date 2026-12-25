"""Enumerating adaptive audit schedules requires a fresh suffix for each erroneous answer."""

import gzip
import hashlib
import io
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_single_fault import base_mask, bound, first_hit, get_path, honest_override, validate_times
from single_fault_eval import mask
from single_fault_scores import case_metrics, exposure, person_risk, read_family, recoveries, risk


@pytest.mark.parametrize(("kind", "n", "length"), [("instant", 21, 85), ("delayed", 4, 218)])
def test_schedules_include_every_founder(kind, n, length):
    for rep in range(n):
        for i in range(20):
            v = mask(kind, rep, i)
            assert v.sum() == length
            assert np.array_equal(v, base_mask(rep, i, kind == "delayed"))
            if kind == "instant":
                assert np.all(v.reshape(85, 8).sum(axis=1) == 1)
            else:
                assert v[:64].all() and np.flatnonzero(v[64:])[0] == rep


def test_little_endian_trace_keeps_first_and_last_bits():
    a = np.zeros((3, 3, 680), dtype="u1")
    a[0, 1, [0, 679]] = 1
    a[2, 2, [2, 11, 398]] = 1
    b = np.packbits(a, bitorder="little").tobytes()
    ref = hashlib.sha256(b).hexdigest()
    h = hashlib.sha256()
    f = gzip.GzipFile(fileobj=io.BytesIO(gzip.compress(b)))
    assert np.array_equal(read_family(f, h), a)
    assert h.hexdigest() == ref and not f.read(1)
    h = hashlib.sha256()
    stream = io.BytesIO(b)
    assert np.array_equal([get_path(stream, h) for _ in range(3)], a)
    assert h.hexdigest() == ref


@pytest.mark.parametrize("limit", [0, 254, 255, 509])
def test_short_or_missing_branches_fail(limit):
    b = bytearray(510)
    b[85] = 1
    with pytest.raises(RuntimeError):
        read_family(io.BytesIO(b[:limit]), hashlib.sha256())


def test_recovery_uses_first_complete_window_and_restarts_each_segment():
    ok = np.zeros((5, 680), bool)
    for row, start in enumerate((160, 182, 183, 280, 281)):
        ok[row, start : start + 19] = True
    ok[4, 300] = True
    expected = [20, 41, 42, 139, 140]
    times = recoveries(ok)
    assert times[:, 0].tolist() == expected
    assert not times[:, 1:].any()
    assert np.array_equal(times, first_hit(ok))


def test_42_inclusive_vs_next_tick():
    ok = np.zeros((2, 680), bool)
    ok[0, 183:202] = True
    ok[1, 184:203] = True
    assert recoveries(ok)[:, 0].tolist() == [42, 43]


@pytest.mark.parametrize("lag,tail", [(0, 600), (4, 596)])
def test_ignore_only_faults_whose_first_effect_is_after_last_deadline(lag, tail):
    q = np.zeros((4, 680), bool)
    q[:, [1, tail, tail + 1]] = True
    q[1, 32:40] = 1
    v = exposure(q, [False, False, True, True], lag)
    assert v == (2, False, Counter({(10, False): 1, (2, True): 1}))


def test_branch_probability_accounts_for_extra_queries():
    # Two clean checks. A wrong first result triggers a third check.
    p = Fraction(1, 5)
    paths = (2, False, Counter({(3, True): 1, (2, False): 1}))
    lo, hi = person_risk(paths, p)
    assert lo == p * (1 - p) ** 2
    assert hi == 1 - (1 - p) ** 2 - p * (1 - p)
    assert lo < hi
    assert risk([paths, paths]) == bound([([2, 3, 2], [False, True, False])] * 2)


def test_first_error_can_shorten_the_remaining_tree():
    tree = (2, False, Counter({(1, True): 1, (2, False): 1}))
    p = Fraction(1, 7)
    assert person_risk(tree, p) == (p, p)
    assert risk([tree]) == bound([([2, 1, 2], [False, True, False])])


@pytest.mark.parametrize("initial", [True, False])
def test_no_fault_mass_and_opposite_outcome(initial):
    path = (1, initial, Counter({(1, not initial): 1}))
    p = Fraction(3, 100)
    result = 1 - p if initial else p
    assert person_risk(path, p) == (result, result)
    assert risk([path])["0"] == [10**12 * initial] * 2


def test_impossible_branch_overlap_rejected():
    with pytest.raises(RuntimeError, match="overlapping paths"):
        person_risk((2, False, Counter({(1, True): 2})), Fraction(1, 2))


@pytest.mark.parametrize("lag,width", [(4, 2), (0, 16)])
def test_trigger_starts_strictly_after_receipt(lag, width):
    plan = np.zeros(680, bool)
    plan[6] = True
    q = np.tile(plan, (2, 1))
    q[1, 7 + lag : 7 + lag + width] = True
    ok = np.ones_like(q)
    sites, judged = validate_times(q, ok, plan, lag)
    assert sites.tolist() == [6] and not judged[1, 6]
    q[1, 6 + lag + width] = False
    with pytest.raises(ValueError, match="unexpected check"):
        validate_times(q, ok, plan, lag)


def test_preserves_knowledge_until_replies_arrive():
    a = np.zeros((2, 3, 680), dtype="u1")
    a[:, 1, 155] = 1
    a[1, 0, 159] = 1
    with pytest.raises(RuntimeError, match="changed before reply"):
        case_metrics(a, np.zeros(680), np.zeros(680), 4, 1)


def test_no_blame_when_the_clean_trajectory_already_fails():
    a = np.zeros((2, 3, 680), dtype="u1")
    a[:, 1, 55] = 1
    m, example, *_ = case_metrics(a, np.ones(680), np.zeros(680), 4, 3)
    assert m["clean_ok"] == m["lost"] == m["safe_cuts"] == 0 and example is None


def test_reporter_cannot_spend_budget_at_an_audit():
    right = np.array([True, True, False, True, False, False, False])
    queries = np.array([0, 0, 0, 0, 1, 0, 0], bool)
    assert honest_override(right, queries, right).tolist() == [1, 1, 0, 1, 0, 1, 0]
