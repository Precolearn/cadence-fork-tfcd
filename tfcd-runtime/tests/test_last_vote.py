"""Exercise adversarial prices on small trees, exhaustive paths and actual paired ledgers."""

import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_last_vote as check
import last_vote_scores as score


@pytest.mark.parametrize("g", range(15))
def test_minimax_all_positive_tree(g):
    assert score.price(g) == check.decision_tree(g) == (0, 3, 3, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10)[g]


@pytest.mark.parametrize("g", range(1, 11))
def test_causal_witness_for_each_single_fault(g):
    for answers in product((False, True), repeat=g):
        base, plain = score.witness(answers)
        for j in range(base + 1):
            n, actions = score.witness(answers, j)
            assert n <= score.price(g) and (not j or n >= j)
            assert actions[0] == answers[0]
            if all(answers):
                assert all(actions)
            gains = np.cumsum([a * (2 * int(y) - 1) for a, y in zip(actions, answers, strict=True)])
            assert gains.min() >= 0
            if j > 1:
                assert plain[0] == actions[0]


def test_reveal_then_protect_singletons():
    # A contradictory first pair consumes the only error. A later no is decisive.
    assert score.witness([1, 0, 1, 1], 1) == (4, [True, False, False, False])
    # A later false no and a true no followed by a false yes are indistinguishable.
    assert score.witness([1, 1, 1, 1], 3) == score.witness([1, 0, 1, 1], 4) == (5, [True] * 4)
    assert score.witness([1, 0, 1, 1]) == (4, [True, False, False, False])
    assert score.witness([0, 1, 1, 1], 1) == (3, [False] * 4)


def test_no_observation_of_an_unpaid_label():
    class Strict:
        def __len__(self):
            return 8

        def __getitem__(self, i):
            assert 0 <= i <= 4
            return 1

    assert score.witness(Strict(), 5) == (7, [True] * 8)


def brute(cases, goal, cap, mode):
    def cost(g):
        return check.bill(g, mode == "clean")

    choices = [
        [(g, cost(g) + (cost(g - b) if mode != "alone" else 0)) for g in range(a + b + 1)]
        for a, b in cases
    ]
    options = [(sum(t for t, _ in rows), sum(p for _, p in rows)) for rows in product(*choices)]
    return dict(
        limit=max(g for g, p in options),
        needed=min((p for g, p in options if g >= goal), default=None),
        possible=max(g for g, p in options if p <= cap),
    )


@pytest.mark.parametrize("seed", range(24))
@pytest.mark.parametrize("mode", ["clean", "one", "alone"])
def test_optimize_both_axes_against_cartesian_product(mode, seed):
    rng = np.random.default_rng(seed)
    cases = [tuple(map(int, x)) for x in rng.integers(0, 4, size=(seed % 5, 2))]
    cap = int(rng.integers(0, 24))
    goal = int(rng.integers(0, 18))
    expected = brute(cases, goal, cap, mode)
    assert score.minimum(Counter(cases), goal, cap, mode) == expected
    assert check.optimum(cases, goal, cap, mode) == expected


def test_cannot_reuse_prefix_at_zero_charge():
    assert score.minimum({(1, 0): 1}, 1, 3, "one") == dict(needed=6, possible=0, limit=1)
    assert score.minimum({(0, 1): 1}, 1, 3, "one") == dict(needed=3, possible=1, limit=1)
    assert score.minimum({(1, 0): 1}, 1, 3, "alone") == dict(needed=3, possible=1, limit=1)
    with pytest.raises(RuntimeError, match="cost rule"):
        score.minimum({}, 0, 1, "unknown")
    with pytest.raises(RuntimeError, match="negative"):
        score.price(-1)


def test_mismatched_early_pair_is_an_error():
    rows = np.zeros((2, 19), np.uint8)
    rows[:, 5] = [2, 3]
    rows[:, 8] = 60
    part = {"key": np.zeros(2), "delta": np.ones(2)}
    assert score.split(rows, part, 0)[1] == 1
    rows[1, 8] += 1
    with pytest.raises(RuntimeError, match="prefix"):
        score.split(rows, part, 0)


def test_all_62_controller_rows_and_favorable_bound():
    saved = json.loads((score.ROOT / "research/evidence/last-vote.json").read_bytes())
    assert saved["paths"] == [check.exhaustive(i) for i in range(13)] == score.finite(12)
    assert saved["protocol"] == score.PLAN
    rows = [v for pair in saved["panels"].values() for v in pair.values()]
    assert len(rows) == 62 and sum(r["goal"] for r in rows) == 205353
    for r in rows:
        s = r["sets"]["started"]
        for c in s, r["sets"]["all"]:
            assert c["one"]["needed"] >= max(c["clean"]["needed"], c["alone"]["needed"])
            assert c["one"]["possible"] <= min(c["clean"]["possible"], c["alone"]["possible"])
        assert r["sets"]["all"]["one"]["needed"] <= s["one"]["needed"] <= r["cap"]
    assert min(r["cap"] - r["sets"]["started"]["one"]["needed"] for r in rows) == 313
