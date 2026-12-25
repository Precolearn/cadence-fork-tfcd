"""Separate survival of old answers from unaided selection and learning after return."""

import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_uncued as check
import uncued_eval as study

from tfcd.artifacts import fixture
from tfcd.solver import LIBRARY


@pytest.mark.parametrize("count", [1, 2, 20, 120])
@pytest.mark.parametrize("target", [0, 1])
def test_opposite_returns_always_split_unlabeled_decisions(count, target):
    rng = np.random.default_rng(8139 + count)
    record = rng.integers(2, size=(count, 7))
    y = rng.integers(2, size=count)
    a = study.score_first(record, y, [target, 1 - target, 4])
    b = study.score_first(record, 1 - y, [target, 1 - target, 4])
    for j in (0, 1, 2, 4, 5):
        assert a[j] + b[j] == count
    assert a[3] == b[3]
    assert a[6] + a[7] == count
    assert a[8] + b[8] == a[6]
    assert a[9] + b[9] == a[7]


@pytest.mark.parametrize(
    "miss,latency", [(0, 20), (1, 20), (2, 21), (23, 42), (24, 43), (101, 120), (102, 0), (120, 0)]
)
def test_first_qualifying_window_includes_the_twentieth_decision(miss, latency):
    x = np.ones((120, 3), int)
    x[:miss, 0] = 0
    score = study.score_live(x, np.ones(120, int), 1)
    assert score == [120 - miss, 120, 120, 120 - miss, max(20 - miss, 0), latency]


@pytest.mark.parametrize("code", [0, 1, 19, 20])
def test_late_and_never_are_separate(code):
    items = []
    for i in range(20):
        reached = [0, 42, 43, 120][(i + code) % 4]
        items.append(dict(scores=[0] * 12, ids=[1, 1, 2], rolling={"0/0": [12, 30, 0, 0, 9, reached]}))
    summary = study.combine(items)
    assert summary == check.aggregate(items)
    assert summary["same_ids"] == 20
    row = summary["rolling"]["0/0"]
    assert (row["by_42"], row["later"], row["not_reached"], row["worst_reached"]) == (5, 10, 5, 120)


@pytest.fixture(scope="module")
def original():
    m, x, y = fixture()
    data = x[0, :420].copy()
    data[300:] = data[300:, [2, 3, 0, 1]]
    truth = y[0, 560:].astype(int)
    args = m[0], data, y[0, :420].astype(int), x[0, 560:], truth
    row, tape = study.branch(*args, "consolidated", LIBRARY)
    return row, tape, truth


def test_checkpoint_fork_matches_raw_accounting(original):
    row, tape, truth = original
    stream = io.BytesIO(tape)
    assert check.read_branch(stream, "consolidated", truth.tolist()) == row
    assert stream.tell() == len(tape)
    assert row["scores"][1] == 120
    assert row["scores"][5] < 120


def test_detect_a_wrong_paired_first_decision(original):
    _, tape, truth = original
    copy = bytearray(tape)
    right = len(copy) - 120 * 192
    copy[right + 11 * 8] ^= 1
    with pytest.raises((ValueError, AssertionError, RuntimeError), match="fork mismatch"):
        check.read_branch(io.BytesIO(copy), "consolidated", truth.tolist())


@pytest.mark.parametrize("shift", [1, 8, 16])
def test_detect_impossible_early_change_in_a_masked_branch(original, shift):
    _, tape, truth = original
    copy = bytearray(tape)
    right = len(copy) - 120 * 192
    copy[right + shift * 192 + 11 * 8] ^= 1
    with pytest.raises((ValueError, AssertionError, RuntimeError), match="early divergence"):
        check.read_branch(io.BytesIO(copy), "consolidated", truth.tolist())


def test_missing_last_update_is_not_a_complete_history(original):
    _, tape, truth = original
    with pytest.raises((ValueError, AssertionError, RuntimeError), match="short frame"):
        check.read_branch(io.BytesIO(tape[:-1]), "consolidated", truth.tolist())
