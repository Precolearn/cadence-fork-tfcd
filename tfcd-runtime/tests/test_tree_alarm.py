"""A static ordering can look just like a reversal. Verify support and worst-case repair separately."""

import hashlib
import sys
from itertools import combinations, product
from math import comb
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_tree_alarm as audit
import tree_alarm_eval as source
import tree_alarm_scores as run

ROOT = Path(__file__).resolve().parents[1]


def test_registered_input_and_retired_estimate():
    assert (
        hashlib.sha256((ROOT / "research/TREE_ALARM_PROTOCOL.md").read_bytes()).hexdigest()
        == source.PLAN
        == audit.PLAN
    )
    assert source.selection()["prior"] == audit.PRIOR
    assert {"har": range(54, 70), "phone": range(70, 78), "watch": range(78, 86)} == source.GROUPS


def test_every_integer_threshold_is_maximal():
    pairs = 0
    for n in range(41, 120):
        for b in (28, 42):
            if b >= n:
                continue
            pairs += 1
            t = run.threshold(n, b)
            assert t == audit.budget(n, b)
            used = 6400 * sum(comb(n - 1, j) for j in range(t + 1))
            assert used <= comb(n, b) < used + 6400 * comb(n - 1, t + 1)
    assert pairs == 156


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7, 9])
def test_single_flips_and_repairs_against_direct_enumeration(n):
    points = np.random.default_rng(n).normal(size=(n, 4))
    pairs = run.edges(points)
    words = np.array(list(product([0, 1], repeat=n)), dtype="u1")
    plain, protected = run.counts(words, pairs)
    flips = np.eye(n + 1, n, dtype="u1")
    a, b = pairs
    for i, flip in enumerate(flips):
        visible = words ^ flip
        all_labels = visible[:, None] ^ flips[None]
        conflicts = (all_labels[:, :, a] != all_labels[:, :, b]).sum(-1)
        assert np.array_equal(plain[:, i], conflicts[:, -1])
        assert np.array_equal(protected[:, i], conflicts.max(-1))


@pytest.mark.parametrize("n", [5, 7, 9, 11])
def test_root_and_cut_code_on_fixed_cardinality_subsets(n):
    rng = np.random.default_rng(171811 + n)
    x = rng.normal(size=(n, 4))
    a, b = run.edges(x)
    hidden = rng.integers(0, 2, n)
    for width in (1, n // 2):
        signatures = set()
        for mask in combinations(range(n), width):
            y = hidden.copy()
            y[list(mask)] ^= 1
            signatures.add((int(y[0]), tuple(y[a] != y[b])))
        assert len(signatures) == comb(n, width)
        for d in range(n):
            assert sum(sum(edges) <= d for _, edges in signatures) <= 2 * sum(
                comb(n - 1, j) for j in range(d + 1)
            )


def canonical(pair):
    return {tuple(sorted(v)) for v in pair.T.tolist()}


@pytest.mark.parametrize("seed", range(5))
def test_equal_length_edges_ignore_arrival_order(seed):
    grid = np.array(list(product(range(4), range(3), [1, 2], [0, 1])), float)
    answer = canonical(run.edges(grid))
    p = np.random.default_rng(seed).permutation(len(grid))
    q = grid[p]
    require = run.edges(q)
    assert canonical(p[require]) == answer
    for n, pair in audit.trees(q, 2):
        assert canonical(pair) == canonical(run.edges(q[:n]))


def test_duplicated_features_stop_only_at_second_observation():
    x = np.random.default_rng(173).normal(size=(82, 4))
    x[61] = x[1]
    assert run.edges(x[:61]) is not None
    assert run.edges(x[:62]) is None
    assert [t for t, _ in audit.trees(x)] == list(range(41, 62))


@pytest.mark.parametrize("length,k", [(41, 23), (65, 38), (83, 41), (120, 40), (120, 59), (120, 77)])
def test_all_positions_and_caps_with_and_without_support(length, k):
    rng = np.random.default_rng([length, k])
    x = rng.normal(size=(length, 4))
    y = (x[:, 0] > 0).astype("u1")
    v = x[:, 2] > 0.2
    r = np.array([y, v, np.arange(length) >= k], dtype="u1")
    r[:2, k:] ^= 1
    t, w = run.first(x, r)
    h, b = audit.timing(x, r)
    assert np.array_equal(t, h) and np.array_equal(w, b)
    assert np.array_equal(run.first(x, 1 - r)[0], t)
    assert np.array_equal(t[:, :, -1], t[:, :, -2])
    assert np.all(t[:, 0] >= t[:, 1]) and np.all(t[:, 0] >= t[:, 2])
    assert np.all(t[:, 0] >= t[:, 3])


def test_final_unobserved_answer_and_future_input_cannot_change_an_earlier_alarm():
    rng = np.random.default_rng(140201)
    x = rng.normal(size=(120, 4))
    y = (x[:, 0] > 0).astype("u1")
    y[48:] ^= 1
    baseline = run.first(x, y[None])[0]
    x[80:] = x[2]
    y[80:] ^= 1
    compared = run.first(x, y[None])[0]
    assert np.array_equal(np.minimum(81, baseline), np.minimum(81, compared))
    assert baseline[0, 0, -1] < 81


def test_uniform_single_posture_is_unsupported_even_if_reversal_fits():
    x = np.random.default_rng(842).normal(size=(120, 4))
    y = np.zeros(120, dtype="u1")
    y[59:] = 1
    t, _ = run.first(x, y[None])
    assert (t[0, 0] == 120).all() and (t[0, 3] == 120).all()
    assert t[0, 1, -1] <= 101


def test_insufficient_remaining_horizon_is_a_miss_even_when_sentinel_is_within_42():
    row = [63, 31, *([63] * 24), 0, 0, 0]
    a = run.describe([row])
    assert a == audit.summarize([row])
    assert a["protected"]["always_timely"] == a["protected"]["possible_false"] == 0
    assert a["protected"]["missed"] == 1


@pytest.mark.parametrize("seed", [0, 7, 83, 65, 408, 1279])
def test_branch_rewards_compare_only_past_disagreements(seed):
    rng = np.random.default_rng(seed)
    c, y = rng.integers(0, 2, (2, 120), dtype="u1")
    histories = rng.integers(0, 2, (3, 120, 2), dtype="u1")
    row = [120, 40 + seed % 38, 120, 77, 46]
    observed = run.route(c, histories, y, row[1], row[2:])
    assert observed == audit.actions(y, c, histories, row)
    assert all(r[5] - r[0] == r[6] - r[7] for r in observed)


def test_two_previous_wins_are_not_enough_and_reset_applies_before_action():
    h = np.zeros((3, 120, 2), dtype="u1")
    y = np.ones(120, dtype="u1")
    a = run.route(y, h, y, 60, [40, 120, 120])[0]
    assert a[:6] == [0, 120, 0, 117, 37, 114]


def test_bad_answers_and_invalid_input_do_not_enter_the_test():
    x = np.ones((82, 4))
    y = np.zeros((1, 82), dtype="u1")
    with pytest.raises((ValueError, RuntimeError), match="receipts"):
        run.first(x, 2 + y)
    x[5] = np.nan
    with pytest.raises((ValueError, RuntimeError), match="observations"):
        run.first(x, y)
