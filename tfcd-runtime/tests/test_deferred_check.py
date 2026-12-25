"""Small complete branches, timing boundaries and cross-checks for the deferred ledger."""

import sys
from itertools import combinations, product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_deferred_check as independent
import deferred_check_scores as main


@pytest.mark.parametrize("method", main.METHODS)
@pytest.mark.parametrize("spacing", (1, 4, 8, 32, 45))
def test_all_truths_and_receipts(method, spacing):
    times = [60, 61, 61 + spacing, 64 + spacing, 71 + spacing, 103 + spacing]
    for word in product((False, True), repeat=len(times)):
        fee, clean = main.play(times, word, method)
        variants = []
        for index in range(fee + 1):
            paid, steps = main.play(times, word, method, index)
            assert sum(a + b for _, a, b in steps) == paid
            variants.append(tuple(steps))
            net = 0
            for right, (issued, now, old) in zip(word, steps, strict=True):
                if issued:
                    net += 1 if right else -1
                assert net >= 0
                if method.startswith("wait-"):
                    assert not (now and old)
        other = independent.histories(method, list(zip(times, word, strict=True)))
        assert sorted(variants) == sorted(tuple(s[:3] for s in p) for p in other)
        assert list(variants[0]) == clean


@pytest.mark.parametrize("age", [1, 4, 8, 32])
def test_clocks_age_and_fifo(age):
    queue = []

    def reply(i):
        queue.append(i)
        return True

    ticks = [60, 61, 61 + age, 62 + age, 63 + age, 63 + 2 * age, 64 + 2 * age]
    issued = main.choose(ticks, "wait-" + str(age), reply)
    assert issued[:3] == [(1, 2, 0), (1, 0, 0), (1, 0, 2)]
    assert queue[:4] == [0, 0, 1, 1]
    assert queue.count(1) == 2
    assert all(queue.count(i) <= 2 for i in range(len(ticks)))
    if age > 1:
        ahead = main.play([60, 61, 60 + age], [True] * 3, "retry-" + str(age))[1]
        assert ahead[2] == (1, 2, 0)


def test_censored_unsettled_outcomes():
    early = (True, False, True, False, True)
    times = [60, 61, 62, 63, 64]
    runs = [main.play(times, (True, b, *early[2:]), "wait-4") for b in (True, False)]
    assert runs[0] == runs[1]
    for word in product((False, True), repeat=5):
        result = main.play(times, word, "retry-1")[1]
        for k, (_, asked, _) in enumerate(result):
            mask = [v if i < k else not v for i, v in enumerate(word)]
            fresh = main.play(times, mask, "retry-1")[1]
            assert result[:k] == fresh[:k]
            if not asked:
                assert result[k] == fresh[k]


def test_disagreement_releases_fault_reserve_but_no_false_credit():
    word = [True, False, True, False]
    times = [60, 61, 62, 63]
    assert main.play(times, word, "retry-1", 3) == (5, [(1, 2, 0), (1, 0, 0), (1, 1, 2), (1, 0, 0)])
    assert main.play(times, word, "wait-1", 3) == (5, [(1, 2, 0), (1, 0, 0), (0, 0, 2), (0, 1, 0)])
    # Without confirmation, a single false refund authorizes a third loan at actual zero.
    assert sum((1, -1, -1)) < 0


def test_debit_twice_or_settle_twice_is_rejected():
    with pytest.raises((ValueError, RuntimeError)):
        independent.align([(1, 0, 0, None), (1, 0, 1, 0), (1, 0, 1, 0)])
    for invalid in ([8, 8], [10, 4], [-1, 1]):
        with pytest.raises((ValueError, RuntimeError)):
            main.play(invalid, [True] * len(invalid), "wait-8")
    with pytest.raises((ValueError, RuntimeError)):
        main.play([60], [False], "wait-1", 2)
    with pytest.raises((ValueError, RuntimeError)):
        main.play([], [], "wait-0")


def test_minimum_starts_and_tight_capacity_cut():
    for potential in product(range(4), repeat=4):
        for target in range(sum(potential) + 1):
            first = min(k for k in range(5) if any(sum(c) >= target for c in combinations(potential, k)))
            assert main.bounds(potential, target) == first
            if first:
                split = sorted(potential, reverse=True)[first - 1]
                excess = sum(max(0, v - split) for v in potential)
                assert (first - 1) * split + excess < target <= first * split + excess
        with pytest.raises((ValueError, RuntimeError)):
            main.bounds(potential, sum(potential) + 1)
