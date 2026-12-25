"""Compare the fee bound to explicit small allocations, hidden owners and raw-vote decisions."""

import sys
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_identity_cost as verifier
import identity_cost_eval as collect
import identity_cost_scores as analysis


def fee(n):
    return n * 2 + int(n > 0)


@pytest.mark.parametrize("size", range(5))
def test_all_small_allocations(size):
    for pairs in product(((0, 0), (0, 1), (0, 2), (1, 0), (2, 0), (1, 1)), repeat=size):
        dp = verifier.curve(pairs)
        prices = analysis.charges(pairs)
        exact = [10**6] * len(dp)
        for picked in product(*(range(a + b + 1) for a, b in pairs)):
            cost = sum(fee(n) + fee(max(0, n - b)) for n, (_, b) in zip(picked, pairs, strict=True))
            exact[sum(picked)] = min(exact[sum(picked)], cost)
        assert dp == exact == [prices(i) for i in range(len(dp))]
        assert prices(len(dp)) is None
        for budget in range(dp[-1] + 2):
            max_ok = max(i for i, n in enumerate(exact) if n <= budget)
            assert analysis.ceiling(len(dp) - 1, prices, budget) == max_ok


def test_an_early_win_can_share_an_existing_reserve():
    # The largest early capacity may be more expensive to activate.
    pairs = [(2, 0), (1, 1)]
    assert [analysis.charges(pairs)(j) for j in range(5)] == [0, 3, 8, 2 * fee(2) + fee(1), 18]
    assert analysis.relax(pairs, 2, 7)["excluded"]
    assert not analysis.relax(pairs, 2, 8)["excluded"]
    assert analysis.relax(pairs, 5, 50)["lower"] is None


@pytest.mark.parametrize("n", range(6))
def test_any_single_loss_can_be_assigned_in_isolation(n):
    for deltas in product((-1, 0, 1), repeat=n):
        worst = min(
            sum(d for d, tag in zip(deltas, bits, strict=True) if tag)
            for bits in product((0, 1), repeat=n)
        )
        assert (worst >= 0) == all(d >= 0 for d in deltas)


@lru_cache(None)
def attainable(wins, cap, fresh=True, left=2):
    if not wins:
        return True
    reset = 2 if fresh else 1
    if left == 0 and attainable(wins - 1, cap, fresh, reset):
        return True
    if cap == 0:
        return False
    return attainable(wins, cap - 1, fresh, max(0, left - 1)) and (
        not fresh or attainable(wins, cap - 1, False, left)
    )


@pytest.mark.parametrize("n", range(12))
def test_small_reply_trees_reach_but_cannot_beat_the_price(n):
    assert attainable(n, fee(n))
    if n:
        assert not attainable(n, fee(n) - 1)


def event(tick, world, good=1, short=9):
    return bytes([0, 0, short, 0, 0, world, 0, *tick.to_bytes(2, "big"), 1, good, 1, 0, 1, 1, 0, 0, 8, 9])


def evaluate(rows, origin=0):
    data = np.frombuffer(b"".join(rows), dtype="u1").reshape(-1, 19)
    result = analysis.inspect(data, origin, 9 + origin)
    assert result == verifier.check_block(rows, origin + 9, origin)
    return result


@pytest.mark.parametrize("origin", [0, 240, 288])
def test_boundary_vote_goes_to_late_even_when_disagreements_are_shared(origin):
    d = analysis.cut(0, 9 + origin, 0)
    values = [event(d - 1, 2), event(d, 2, 0), event(d - 1, 3), event(d, 3)]
    w = evaluate(values, origin)
    assert w["paired"] == 1
    assert w["all"]["lower"] == 8 and w["all"]["solo"] == 5
    assert w["required"] == 2
    with pytest.raises(RuntimeError, match="visible prefix"):
        analysis.inspect(
            np.frombuffer(b"".join(values[1:]), dtype="u1").reshape(-1, 19), origin, 9 + origin
        )
    with pytest.raises(ValueError, match="unequal pair"):
        verifier.check_block(values[1:], 9 + origin, origin)


def test_negative_target_needs_no_wins_in_relaxation():
    v = evaluate([event(650, 3, 0)])
    assert v["required"] == -1
    assert v["all"]["lower"] == 0 and not v["all"]["excluded"]


def test_archived_byte_does_not_select_the_draws(tmp_path, monkeypatch):
    log = {}

    def mock_rows(archive, out, reps, *, origin):
        log.update(reps=list(reps), origin=origin)
        return b"", "unused"

    monkeypatch.setattr(collect, "extract", mock_rows)
    monkeypatch.setattr(
        collect,
        "digest",
        lambda f: {".zip": collect.SOURCE, ".md": collect.PROTOCOL, ".json": collect.PARENT}[f.suffix],
    )
    collect.capture(tmp_path / "har.zip", tmp_path / "trial")
    assert log == dict(reps=list(range(297, 345)), origin=288)
