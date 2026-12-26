"""Exercise exact alarms, the issued reward and the individual account."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from fractions import Fraction
from itertools import product

from check_disagreement_replay import ORDERS
from check_disagreement_route import choices
from disagreement_route_eval import ALL
from disagreement_route_scores import POLICIES, decode, mixture, receipt, run, trial


@pytest.mark.parametrize("name", POLICIES)
def test_all_short_paths_match_an_independent_issued_feedback_machine(name):
    for n in range(8):
        for actual in product(range(2), repeat=n):
            votes = [2 * x - 1 for x in actual]
            path, state = run(votes, name)
            control, s = choices(name, [1] * n, [0] * n, actual)
            assert (path, state) == (bytes(control), s)
            assert state[0] == sum(v for b, v in zip(path, votes, strict=True) if b & 2)
            if not name.endswith("_free"):
                assert state[1] >= -1
                if state[5]:
                    assert state[0] == -1


@pytest.mark.parametrize("name", POLICIES)
def test_current_and_future_rewards_do_not_change_an_issued_decision(name):
    ds = [1, 1, -1, -1, 1] * 10
    reference = run(ds, name)[0]
    for j in range(len(ds)):
        other = run(ds[:j] + [-v for v in ds[j:]], name)[0]
        assert reference[: j + 1] == other[: j + 1]


@pytest.mark.parametrize(
    "code,n,level,want",
    [
        (0x120400800408040041000801040080002125F, 145, 40, False),
        (0x408008080104040802080800001020041088F, 151, 20, True),
    ],
)
def test_binary64_can_disagree_in_both_directions(code, n, level, want):
    state = (0, 0, 0, 1)
    exact = [Fraction(0)] * 3
    naive = [0.0] * 3
    for symbol in bin(code)[2:].zfill(n):
        d = 1 if symbol == "1" else -1
        state, decision = mixture(state, d, level)
        exact = [(v + 1) * (1 + Fraction(j * d, 4)) for j, v in enumerate(exact, 1)]
        naive = [(v + 1) * (1 + j * d / 4) for j, v in enumerate(naive, 1)]
        assert decision == (sum(exact) >= 3 * level)
        assert [Fraction(v, state[-1]) for v in state[:3]] == exact
    assert decision is want
    assert (sum(naive) / 3 >= level) != want


@pytest.mark.parametrize("mode", ["two", "start_a", "mixture", "blind", "last", "all_cap"])
def test_observed_reward_identifies_the_other_binary_arm(mode):
    a = np.arange(120) % 2
    k = 1 - a
    y = (np.arange(120) % 5 < 2).astype(int)
    votes = np.where(a == y, 1, -1).tolist()
    path, _ = run(votes, mode)
    assert receipt(a, k, y, path) == votes


def test_identical_choices_not_scored_as_switching_evidence():
    all_wrong = np.zeros((5, 620), dtype=np.uint8)
    all_wrong[-1] = 1
    scores, counts, details, luck, _ = trial(all_wrong)
    assert counts == [0, 0, 620, 1, 0]
    assert not any(scores) and luck == 0
    assert not any(r[2] or r[3] or r[4] for r in details)


def test_no_budget_reloaded_by_new_evidence():
    votes = [1, 1, -1] + [1] * 20
    path, stats = run(votes, "two")
    assert path[:3] == bytes([0, 0, 3])
    assert path[3:] == bytes([1]) * 20
    assert stats[:6] == [-1, -1, 1, 1, 20, 1]
    assert run(votes, "two_free")[1][0] == 19


def test_signed_margin_not_streak_before_threshold():
    votes = [-1, 1, -1, 1, 1, -1, 1, -1, -1, 1]
    path, stats = run(votes, "two_free")
    assert path == bytes([0] * 5 + [3] * 4 + [0])
    assert stats[2] == 2


def test_bad_names_short_rows_and_training_votes_rejected():
    with pytest.raises(RuntimeError, match="policy"):
        run([], "unknown")
    with pytest.raises(RuntimeError, match="width"):
        decode(b"x")
    bad = bytearray(17000)
    bad[85] = 1
    with pytest.raises(RuntimeError, match="warmup"):
        decode(bytes(bad))
    assert decode(bytes(17000)).shape == (20, 2, 5, 620)


def test_no_seed_collisions():
    assert list(ALL) == ORDERS
    assert len(set(ALL)) == 1032
