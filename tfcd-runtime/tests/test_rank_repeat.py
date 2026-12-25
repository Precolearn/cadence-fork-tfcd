"""The selected pair cannot depend on unseen reports, including the current one."""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_rank_repeat as independent
import rank_repeat_scores as study
from context_shift_scores import alarm


@pytest.mark.parametrize("width", [1, 2, 5, 8])
@pytest.mark.parametrize("cut", [40, 57, 77])
def test_branch_matches_counterfactual_reference(width, cut):
    rng = np.random.default_rng([13043, width, cut])
    bank = rng.integers(0, 2, size=(120, width), dtype=np.uint8)
    labels = rng.integers(0, 2, size=120, dtype=np.uint8)
    saved = np.full((120, 8), 255, dtype="u1")
    saved[:, :width] = bank
    got = study.path(bank, labels, cut)
    assert got == independent.reconstruct(saved.tobytes(), labels, cut)
    if width == 1:
        assert got["pair_best"] == -1 and not got["positions"]
        assert got["times"] == [[0, 0]] * 3
        assert got["means"] == [[0, 0]] * 3
    inverted = study.path(bank, 1 - labels, cut)
    assert [x[1] for x in got["times"]] == [x[1] for x in inverted["times"]]
    assert got["means"] == inverted["means"]
    assert got["positions"] == inverted["positions"]


def test_pair_uses_only_past_and_first_tie():
    context = np.zeros((120, 4), int)
    context[:20, 1:3] = 1
    for pattern in (0, 1):
        context[20:] = pattern
        context[20:, 3] = 1 - pattern
        a, b, j = study.pairs(context)
        assert (a[j], b[j]) == (0, 1)


@pytest.mark.parametrize("gap", [0, 1, 2, 3, 4, 19, 20])
def test_single_receipt_can_close_a_two_point_gap(gap):
    errors = np.zeros((120, 2), bool)
    errors[:gap, 0] = True
    errors[20:, 1] = True
    a, b, _ = study.pairs(errors)
    assert study.first_pair(errors, a, b)[0] == (40 if gap > 2 else 0)
    assert study.first_pair(errors, a, b)[0] == alarm(errors, "rank")


def test_all_pairs_match_full_perturbation_at_every_alarm():
    guesses = np.random.default_rng(211).integers(0, 2, size=(120, 8))
    x, y, _ = study.pairs(guesses)
    result = study.first_pair(guesses, x, y)
    for val, pair in zip(result, combinations(range(8), 2), strict=True):
        assert val == alarm(guesses[:, pair], "rank")


def test_last_reply_has_no_later_question():
    mat = np.zeros((120, 2), int)
    mat[:20, 0] = 1
    mat[-3:, 1] = 1
    assert study.first_pair(mat, *study.pairs(mat)[:2]).tolist() == [0]
    mat[-4, 1] = 1
    assert study.first_pair(mat, *study.pairs(mat)[:2]).tolist() == [119]


@pytest.mark.parametrize(
    "late,good", [(0, False), (39, False), (40, False), (41, True), (82, True), (83, False)]
)
def test_timing_uses_first_warning_only(late, good):
    assert study.status(dict(cut=40, times=[[late], [late], [late]]), 0) == [late > 0, late > 0, good]
