"""Verify unconditional and conditional finite-population probabilities by direct enumeration."""

import json
import sys
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_finite_risk as independent
import finite_risk_scores as study


def expanded(total, n):
    marks = sorted({study.rank(k, u, n) for k in range(n + 1) for u in range(k + 1) if u > k - u + 2})
    worst = {key: (0, 0, 0) for key in marks}
    for a in range(total + 1):
        for b in range(total - a + 1):
            scores = []
            flat = [1] * a + [-1] * b + [0] * (total - a - b)
            for sample in combinations(range(total), n):
                seen = [flat[j] for j in sample]
                if sum(v for j, v in enumerate(flat) if j not in sample) >= 0:
                    continue
                for p in range(-1, n):
                    reported = [(-z if j == p else z) for j, z in enumerate(seen)]
                    if sum(reported) <= 2:
                        continue
                    scores.append((sample, study.rank(n - reported.count(0), reported.count(1), n)))
            for key in marks:
                bad = len({s for s, q in scores if q <= key})
                if bad > worst[key][0]:
                    worst[key] = (bad, a, b)
    return [(key, *worst[key]) for key in marks]


@pytest.mark.parametrize("n", range(2, 7))
@pytest.mark.parametrize("r", range(1, 5))
def test_full_table_matches_every_early_subset_and_corruption(n, r):
    expected = expanded(n + r, n)
    assert list(study.worst_histogram(n + r, n)) == expected
    assert independent.distribution(n + r, n) == expected


@pytest.mark.parametrize("k", range(1, 21))
@pytest.mark.parametrize("r", [1, 2, 5, 8, 11, 20, 73])
def test_conditional_peak_matches_every_total_winner_count(k, r):
    risks, size = independent.risk_by_count(k, r)
    for u in range(1, k + 1):
        assert study.conditional_mass(k, r, u) == (risks[u], size)
    if r == 1:
        assert risks[k] == 2 and size == k + 1
    for m in (1, 2, 8):
        want = min(
            (u for u in range(1, k + 1) if 2 * u > k + 2 and 20 * m * risks[u] <= size), default=k + 1
        )
        assert study.threshold(k, r, m) == want


@pytest.mark.parametrize("m", range(1, 9))
def test_each_gate_has_a_strict_failing_successor(m):
    rule = study.certificate(40, m)
    assert list(rule) == independent.gate(40, m)
    size, accepted, a, x, y, rejected, b, z, w = rule
    assert size == comb(40, 20)
    assert 20 * m * a <= size < 20 * m * b
    assert accepted < rejected and x + y <= 40 and z + w <= 40


@pytest.mark.parametrize("seed", range(24))
def test_actual_relabeling_priority_and_unknown_order(seed):
    rng = np.random.default_rng(seed)
    flags = rng.integers(2, size=(2 + seed % 8, 40), dtype="u1").astype(bool)
    out, moves = study.compare(flags)
    stats, tape = independent.evaluate(flags.tolist())
    assert moves.astype("u1").tobytes() == tape
    assert all(
        stats[method + "_" + field] == value
        for method, a in out.items()
        for field, value in zip(study.FIELDS, a, strict=True)
    )
    assert not moves[-1].any()
    # Only the offline conditional control can use future agreement counts.
    flags[:, 20:] = rng.integers(2, size=flags[:, 20:].shape)
    _, after = study.compare(flags)
    assert np.array_equal(moves[[0, 2, 3]], after[[0, 2, 3]])


def test_all_successes_can_hide_the_losing_suffix():
    flags = np.array([[0] * 20 + [1] * 20, [1] * 20 + [0] * 20], bool)
    out, choice = study.compare(flags)
    assert out["length"][0:2] == [0, 0] and (choice[2] == 1).all()
    assert out["unseen"][0:2] == [20, 20]
    flags[:, 20:] = False
    _, choice = study.compare(flags)
    assert not choice[1].any() and choice[2].all()


def test_ties_prefer_the_default_then_h():
    flags = np.r_[np.zeros((1, 40), bool), np.ones((2, 40), bool)]
    _, choice = study.compare(flags)
    assert (choice[:3] == 1).all()
    _, choice = study.compare(flags[[1, 2, 0]])
    assert not choice.any()


def test_no_regression_is_not_promised_after_selection():
    proof = json.loads((study.ROOT / "research/evidence/finite-risk.json").read_bytes())
    assert proof["protocol"] == study.PLAN and proof["primary"] == ["dual64", "fixed40-all", "length"]
    for cells in proof["cells"].values():
        a = cells["dual64"]["fixed40-all"]
        assert a["size"] == 3600 and a["length_risk"] == 0 and a["lead_risk"] > 0
        assert cells["dual64"]["arranged-local"]["length_risk"] > 0
    assert sum(v["dual64"]["fixed40-all"]["passed"]["length"] for v in proof["cells"].values()) == 1
