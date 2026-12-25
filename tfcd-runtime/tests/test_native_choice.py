"""Small exhaustive checks for information and handoff ceilings."""

import sys
from collections import Counter
from itertools import pairwise, product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_native_choice import segments
from native_choice_eval import (
    evaluate,
    make_pool,
    opportunities,
    switch_curve,
    table_scores,
    transfer_wins,
)


def binary_path(a, h):
    return dict(action=a, local=h, context="0" * len(a), safe="0" * len(a))


def brute(a, h):
    best = [0] * len(a)
    for choices in product((0, 1), repeat=len(a)):
        cost = sum(x != y for x, y in pairwise(choices))
        hits = sum((a[i] if v else h[i]) for i, v in enumerate(choices))
        best[cost] = max(best[cost], hits)
    return [max(best[: b + 1]) for b in range(len(a))]


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_two_switch_calculations_match_all_small_histories(n):
    for cases in product(range(4), repeat=n):
        a = [v // 2 for v in cases]
        h = [v % 2 for v in cases]
        victories = [x > y for x, y in zip(a, h, strict=True) if x != y]
        baseline = cases.count(3)
        expected = brute(a, h)
        assert segments(a, h, range(n)) == expected
        assert [baseline + c for c in switch_curve(victories, range(n))] == expected
        assert expected[-1] == n - cases.count(0)


def test_no_change_needed_if_all_agree():
    assert switch_curve([]) == [0] * 6
    assert segments([1, 0, 1], [1, 0, 1]) == [2] * 6


def test_only_prior_comparisons_determine_gate():
    path = binary_path("0000000011", "0000000000")
    same = list(opportunities(path, "0000000011", 8))
    other = list(opportunities(path, "0000000000", 8))
    assert same[0][:2] == other[0][:2]
    assert same[0][2] and not other[0][2]
    assert same[1][1][0] == 1 and other[1][1][0] == -1


def test_common_losses_do_not_disappear_from_the_queue():
    path = binary_path("000001001", "000000000")
    _, key, ok = next(opportunities(path, "000001110", 8))
    assert not ok
    assert key[0] == 1 and key[2] == (1, 0, 0)
    assert key[3] == ((1, 0), (0, 0), (0, 0))


def test_context_change_is_available_before_deciding():
    path = binary_path("000000001", "000000000")
    _, a, _ = next(opportunities(path, "111111110", 8))
    path["context"] = "000000001"
    _, b, _ = next(opportunities(path, "111111110", 8))
    assert a[:4] == b[:4]
    assert a[-1][2] is False and b[-1][2] is True


def test_safety_action_must_be_local():
    path = binary_path("000000001", "000000000")
    path["safe"] = "000000001"
    with pytest.raises(RuntimeError, match="safety decision"):
        list(opportunities(path, "111111110", 8))


def test_forced_history_cannot_be_used_in_an_incomplete_window():
    path = binary_path("000000001", "000000000")
    path["safe"] = "000000010"
    with pytest.raises(RuntimeError, match="incomplete history"):
        list(opportunities(path, "000000000", 8))


def test_scoring_every_net_rule_does_not_double_count_agreement():
    pairs = [[2, 5], [4, 2], [2, 1], [6, 8], [1, 0], [0, 1], [2, 3]]
    outcomes = table_scores(7, pairs)
    brute_scores = [
        7 + sum(row[c] for row, c in zip(pairs, sel, strict=True)) for sel in product((0, 1), repeat=7)
    ]
    assert len(outcomes) == 128
    assert sorted(outcomes) == sorted(brute_scores)
    assert max(outcomes) == 7 + sum(map(max, pairs))
    assert outcomes[0] == 7 + sum(row[0] for row in pairs)
    assert outcomes[-1] == 7 + sum(row[1] for row in pairs)


def test_held_out_founder_is_removed_from_both_sources_and_never_from_test():
    def row(i, track, outcome):
        return {
            "track": track,
            "index": i,
            "truth": "0" * 60 + outcome,
            "paths": {"native": binary_path("0" * 60 + "1", "0" * 61)},
        }

    rows = [row(1, "real", "0"), row(1, "real", "0"), row(2, "real", "1"), row(2, "repeat", "0")]
    pool, by_id = make_pool(rows, "native")
    item = ("net3", 0)
    assert pool[item] == -1
    assert transfer_wins(pool, by_id[1], item)
    assert not transfer_wins(pool, by_id[2], item)
    assert not transfer_wins(Counter(), Counter(), item)
    assert not transfer_wins(by_id[1], by_id[1], item)


def test_substituting_a_different_ledger_fails_before_scoring(tmp_path):
    ledger = tmp_path / "events.jsonl"
    ledger.write_bytes(b"{}\n")
    with pytest.raises(RuntimeError, match="unverified native actions"):
        evaluate(ledger)
