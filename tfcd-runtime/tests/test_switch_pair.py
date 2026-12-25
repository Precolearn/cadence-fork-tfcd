"""A report error and a genuine rule change first look identical."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_switch_pair import compare, tally, with_votes
from switch_pair_eval import WORLDS, choose, evaluate, scores, variant


@pytest.mark.parametrize("cut", [144, 316, 404, 576])
def test_unchanged_and_bad_report_differ_only_at_cut(cut):
    raw = np.arange(680) % 2
    orig = raw.copy()
    (a, ra), (b, rb), (c, rc) = [variant(raw, cut, w) for w in WORLDS]
    assert len(a) == len(b) == len(c) == 21
    assert np.array_equal(a, b) and np.array_equal(ra, a) and np.array_equal(rc, c)
    assert (b != c).all() and np.where(ra != rb)[0].tolist() == [0]
    assert rb[0] == rc[0] and (rb[1:] != rc[1:]).all()
    assert np.array_equal(orig, raw)


def test_trigger_uses_reported_target_not_truth_and_forgets_fourth_vote():
    # C always chooses 1, H always 0.
    won = (1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0)
    mistaken = (1, 0, *won[2:])
    assert choose([won, mistaken], 7, 1, 0) == 0
    assert choose([won, won, mistaken], 7, 1, 0) == 1
    assert choose([won, won, mistaken, mistaken], 7, 1, 0) == 0
    truth = [1] * 8
    altered = [1, 1, 1, 0, 0, 0, 0, 0]
    fields = (0, 0, 1, 0, 1)
    assert with_votes(5, truth, altered, fields, truth, truth, [0] * 5)[-1] == 0
    assert with_votes(5, truth, truth, fields, truth, truth, [0] * 5)[-1] == 1


def test_switch_only_replaces_one_answer():
    rows = np.array([[1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1]], dtype="u1")
    results = scores(rows)
    assert results == tally(rows.tolist())
    assert results["all"]["switch_H"] == results["all"]["replace_H"] == results["all"]["P"] == 2
    assert results["all"]["A"] == results["all"]["switch_C"] == 1
    assert results["changed"]["PA_both"] == results["changed"]["CH_both"] == 0


def test_no_switch_requires_same_cue():
    rows = np.zeros((1, 11), dtype="u1")
    rows[0, 6] = 1
    with pytest.raises(RuntimeError, match="agree off switch"):
        scores(rows)


def make_trio(n):
    data = np.zeros((n, 3, 20, 11), dtype="u1")
    data[:, 2, :, :2] = 1
    return data


def test_no_divergence_bucket_and_strict_majority():
    trio = make_trio(4)
    trio[:2, 2, -1, 2:4] = 1
    got = evaluate(trio)
    assert got == compare(trio.tolist())
    assert got["joint"]["10"] == [4, 0, 0, 0, 0, 0, 0, 0]
    assert got["joint"]["20"] == [2, 2, 0, 0, 0, 0, 0, 0]
    assert not got["detects"] and not got["selects"]
    assert got["divergent_context"][-1] == 2 and got["divergent_action"][0] == 4
    trio[2, 2, 1, 3] = 1
    assert evaluate(trio)["detects"]


def test_only_flip_is_distinct_from_joint_detection():
    trio = make_trio(8)
    for k in range(8):
        for j in range(3):
            if k & (4 >> j):
                trio[k, j, 2, 3] = 1
    result = evaluate(trio)
    assert result == compare(trio.tolist())
    assert result["joint"]["3"] == [1] * 8
    assert not result["detects"]


def test_first_step_cannot_already_distinguish_fault():
    trio = make_trio(1)
    trio[0, 2, 0, 3] = 1
    with pytest.raises(RuntimeError, match="early separation"):
        evaluate(trio)


def test_all_three_worlds_must_match_each_base():
    trio = make_trio(1)
    trio[0, 2, 1, 3] = 1
    trio[0, 2, 1, 5] = 1
    assert evaluate(trio)["selects"]
    trio[0, 0, 3, 9] = 1
    assert not evaluate(trio)["selects"]


@pytest.mark.parametrize("seed", [231, 1, 413])
def test_complementary_first_labels_same_answers(seed):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 2, size=(60, 3, 20, 11), dtype="u1")
    arr[:, 2, 0, 2:] = arr[:, 1, 0, 2:]
    arr[:, 2, 0, 0] = 1 - arr[:, 1, 0, 0]
    arr[:, :, :, 6] = np.where(arr[:, :, :, 3], arr[:, :, :, 6], arr[:, :, :, 4])
    got = evaluate(arr)
    assert got == compare(arr.tolist())
    for item in ("A", "H", "P", "C", "M", "C3", "M3", "switch_H", "switch_C", "replace_H", "replace_C"):
        assert sum(got["first"][key]["all"][item] for key in ("fault", "flip")) == 60
