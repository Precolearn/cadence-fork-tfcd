"""A correct count in both regions need not reject a later global onset."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_probe_timing as check
import probe_timing_scores as score


def test_all_five_clock_schedules_against_distinct_cause_histories():
    # Unchanged, all suffix flips in either region or both. One corrupted clock per world.
    for word in product(range(4), repeat=5):
        ok = True
        for true in (1, 2, 3):
            actual = [x & true for x in word]
            for alternative in set(range(4)) - {true}:
                for t in range(6):
                    other = [(x & alternative) if i >= t else 0 for i, x in enumerate(word)]
                    if sum(b != a for a, b in zip(actual, other, strict=True)) <= 2:
                        ok = False
        assert score.robust(word) == check.permitted(word) == ok


def test_spreading_six_total_requests_is_not_enough():
    tape = score.schedule("spread")
    assert score.covers(tape[24:]) and not score.robust(tape[24:])
    # Sides 0,1,0,1,both. Region 1 changed at 24 vs all changing at 25.
    local = tape.copy() & 2
    local[:24] = 0
    global_late = tape.copy()
    global_late[:25] = 0
    local[26] ^= 1
    global_late[28] ^= 1
    assert local[24:29].tolist() == [0, 2, 1, 2, 2]
    assert np.array_equal(local[:29], global_late[:29])
    proof = score.limits(tape, np.stack([local, global_late]))
    assert np.all(proof[:, 2:] >= 29)


@pytest.mark.parametrize("clock", [0, 1, 2, 26, 28, 29, 47, 72, 87, 111, 115])
def test_partial_corruption_and_no_future_measurement(clock):
    p = score.schedule("compact")
    q = score.bad_rows(p)
    visible = score.limits(p, q)
    assert (visible[:, 0] == 116).all()
    probe = np.zeros((4, 116), "u1")
    probe[:, 24:] = p[24:]
    probe[:, clock] ^= np.arange(4, dtype="u1") & p[clock]
    end = score.limits(p, probe)
    assert np.all(end[:, 3] == 116)
    assert (np.minimum(end, clock) == np.minimum(end[0], clock)).all()
    # Replacing the suffix by zero may destroy a later certificate, never a past decision.
    shifted = probe.copy()
    shifted[:, clock:] = 0
    assert np.array_equal(np.minimum(end, clock), np.minimum(score.limits(p, shifted), clock))


def test_error_unit_is_a_clock_not_a_single_bit():
    assert check.until_second(3) == 116
    assert check.until_second(3 + 4) == 1
    assert check.until_second((3 << 46) + (2 << 230)) == 115
    p = score.schedule("compact")
    q = np.zeros(116, "u1")
    q[0] = 3
    q[26:] = p[26:]
    table = score.limits(p, q[None, :])[0]
    assert table[3] == 116 and max(table[:3]) < 29


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8])
def test_literal_compatibility_of_every_initial_pair_and_possible_onset(n):
    g = np.array([3, 3, 1, 0, 2, 3, 2, 1][:n], "u1")
    values = np.array(list(product(*[[j for j in range(4) if (j & mask) == j] for mask in g])), "u1")
    observed = score.limits(g, values, start=3)
    for mode in range(4):
        expected = np.zeros(len(values), int)
        for old, t in product(range(4), range(min(3, n), n + 1)):
            signal = (old ^ ((np.arange(n) >= t) * mode)) & g
            valid = (values != signal).cumsum(1) <= 1
            expected = np.maximum(expected, valid.sum(1))
        assert np.array_equal(observed[:, mode], expected)


@pytest.mark.parametrize("name", [*score.SETUPS, *score.WITNESSES])
def test_pareto_witnesses_and_falsified_claims(name):
    path = score.ROOT / "research/evidence/probe-timing.json"
    report = json.loads(path.read_bytes())
    assert report["protocol"] == check.PLAN == score.PLAN
    record = report["results"][name]
    p = score.schedule(name)
    assert p.tolist() == check.plan(name)
    assert np.array_equal(score.bad_rows(p), check.faults(p.tolist()))
    assert record["count"] == list(score.count(p))
    assert record["coverage"] == score.robust(p[24:]) and record["three_each"] == score.covers(p[24:])
    assert record["coverage"] == (name not in ("single", "spread", "middle", "missing"))
    for kind, case in record["cases"].items():
        metrics = dict(zip(report["labels"], case["all"], strict=True))
        assert metrics["paths"] == record["faults"] * case["total"]
        if kind in score.MODES:
            assert not (metrics["wrong"] or metrics["void"] or metrics["early"])
            if record["coverage"]:
                assert case["complete"] == case["total"]
                if kind != "fixed":
                    assert 0 <= metrics["latest"] <= 8
        elif kind == "detached":
            assert not metrics["alarm"] and metrics["unresolved"] == metrics["paths"]
        elif kind == "late":
            assert metrics["wrong"] and metrics["void"] and case["complete"] < case["total"]


def test_frontier_cost_and_bound_witnesses():
    report = json.loads((score.ROOT / "research/evidence/probe-timing.json").read_bytes())
    assert [[q + 6, b] for q, b in score.solve(92)] == report["frontier"] == check.cost_curve()
    assert report["missing"] == score.shortfall()
    for name in ("early_single", *score.WITNESSES):
        q, b = score.count(score.schedule(name))
        assert [q, b] in report["frontier"]
