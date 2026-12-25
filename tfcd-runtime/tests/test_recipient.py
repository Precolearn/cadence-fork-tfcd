"""The current outcome must never contribute to its own confirmation."""

import itertools
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_recipient import advantage, audit, decisions, recount
from recipient_eval import COLUMNS, opportunities, reconcile, stack, window


def make_stream(size=112):
    records = np.zeros((size, 17), dtype="u1")
    records[:, 2] = 1
    records[:, 6] = 1
    tick = np.arange(size)
    phase = np.column_stack([tick >= 60, (tick > 60) & (tick <= 80), (tick > 85) & (tick <= 105)])
    return records, np.ones(size, dtype="u1"), np.zeros(size, dtype="u1"), np.full(size, 16), phase


def test_current_and_future_answers_are_unavailable_even_at_a_cut():
    rows, y, k, p, mask = make_stream()
    ref = opportunities(rows, y, p, k, mask, 0)
    y[60:] = 0
    alt = opportunities(rows, y, p, k, mask, 0)
    assert ref[0].tolist() == [0, 0, 60, 16, 0, 0, 1, 0, 0, 8, 16, 16]
    assert alt[0].tolist() == ref[0].tolist()
    assert list(alt[:, 2]) == [60, 61, 62]
    assert list(alt[:, 0]) == [0, 2, 2]
    assert next(decisions(rows, y, p, k, 60, 85, 0))[0] == 60


def test_opposite_votes_and_absent_person_eligible_only_for_pooled_criterion():
    rows, y, k, p, mask = make_stream()
    rows[52:60, 5:7] = [1, 0]
    y[52:60] = 0
    p[52:60] = 8
    t = opportunities(rows, y, p, k, mask, 1)
    assert list(t[0, -3:]) == [0, 8, 8]
    assert list(t[1, -3:]) == [1, 9, 9]
    rows[60, 6] = rows[60, 5]
    assert opportunities(rows, y, p, k, mask, 1)[0, 2] == 61


@pytest.mark.parametrize("r", [0, 1])
@pytest.mark.parametrize("seed", [3, 72, 193])
def test_vector_replay_matches_causal_history_across_byte_boundaries(r, seed):
    rng = np.random.default_rng(seed)
    rows, y, k, p, mask = make_stream(680)
    rows[:, 4:8] = rng.integers(0, 2, (680, 4))
    y[:] = rows[:, 6]
    y[::11] ^= 1
    k[:] = rng.integers(0, 2, 680)
    p[:] = rng.choice([4, 16, 20, 22], 680)
    expected = [
        [phase, j // 256, j % 256, user, a, h, c, m, q, n, 8 + personal, 8 + direction]
        for j, phase, user, a, h, c, m, q, n, personal, direction in decisions(rows, y, p, k, 60, 85, r)
    ]
    found = opportunities(rows, y, p, k, mask, r)
    assert found.tolist() == expected
    assert set(found[:, 1]) == {0, 1, 2}


@pytest.mark.parametrize("size", range(1, 9))
def test_expected_gain_for_equal_number_of_loans_by_enumeration(size):
    for wins in range(size + 1):
        gains = [1] * wins + [-1] * (size - wins)
        for take in range(size + 1):
            all_picks = [sum(x) for x in itertools.combinations(gains, take)]
            expect = Fraction(sum(all_picks), len(all_picks))
            k_good = min(wins, take)
            selected = [k_good, take - k_good, wins - k_good, size - wins - (take - k_good)]
            assert advantage([selected]) == round(1000 * (sum(gains[:take]) - expect))


def opportunity(won, lead, person=16, phase=0, rep=9):
    return bytes([1, 1, rep, 0, 1, 3, phase, 1, 0, person, int(won), 1, 0, 1, 1, 0, 2, 8, 8 + lead])


def sample(lines):
    return np.frombuffer(b"".join(lines), "u1").reshape(-1, len(COLUMNS))


def test_masks_distinguish_strict_robust_and_id_permissions():
    rows = sample([opportunity(True, d) for d in [-4, 0, 1, 2, 3, 6]])
    assert stack(rows).sum(0).tolist() == [6, 4, 2, 6, 6, 0, 6, 0]


@pytest.mark.parametrize("change", ["phase", "person", "batch", "none"])
def test_random_controls_stratify_instead_of_rewarding_smaller_volume(change):
    lines = [
        opportunity(True, 3),
        opportunity(
            False,
            0,
            phase=int(change == "phase"),
            person=18 if change == "person" else 16,
            rep=12 if change == "batch" else 9,
        ),
    ]
    stats, _, _ = window(sample(lines))
    assert stats == audit(lines)
    assert stats["methods"][0] == [2, 0, 0]
    assert stats["methods"][1] == [1, 1, 1000 if change == "none" else 0]


def test_missing_events_do_not_grant_strict_improvement():
    rows = sample([])
    assert window(rows)[0] == audit([])
    assert all(not any(v["passed"]) for v in recount(b"").values())


def test_independent_summary_detects_person_substitution_and_phase_overlap():
    record = opportunity(True, 2, phase=1)
    original = recount(record)
    modified = recount(opportunity(True, 2, phase=1, person=18))
    old, new = (x["dual64/known"]["windows"] for x in (original, modified))
    assert old["return"]["methods"] == new["return"]["methods"]
    assert old["aligned"]["people"] != new["aligned"]["people"]
    rows, y, k, p, mask = make_stream()
    mask[63, 1:] = True
    with pytest.raises(RuntimeError, match="overlapping"):
        opportunities(rows, y, p, k, mask, 0)


def test_person_and_cell_reconciliation_fail_separately():
    rows = np.zeros((32, 31), int)
    old = {
        "people": {"return": {"1": [0] * 17}},
        "batches": [{"worlds": {"return": [0] * 17}} for _ in range(8)],
    }
    parent = {"cells": {f"native/{side}": {str(r): old for r in [0, 1]} for side in [0, 1]}}
    reconcile(parent, "native", "return", rows, rows)
    rows[0, 1] = 1
    with pytest.raises(RuntimeError, match="old batch"):
        reconcile(parent, "native", "return", rows, rows)
    old["batches"][0]["worlds"]["return"][15] = 1
    with pytest.raises(RuntimeError, match="old person"):
        reconcile(parent, "native", "return", rows, rows)
