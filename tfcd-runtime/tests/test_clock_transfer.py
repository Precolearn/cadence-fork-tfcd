"""Local counterexamples and small exhaustive checks for the clock transfer bound."""

import json
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_clock_transfer as independently
import clock_transfer_history as history
import clock_transfer_scores as analysis
from check_clock_transfer_bound import accounting
from core_ablation_ceiling import mandatory

from tfcd.artifacts import fixture

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sealed():
    return json.loads((ROOT / "research/evidence/clock-transfer.json").read_bytes())


@pytest.mark.parametrize("p", range(4))
def test_bill_reacts_only_to_a_paid_loss(p):
    base = history.billed(p, [])
    j = 64 + p
    assert base.sum() == 218 and base[:676].sum() == 217
    assert np.array_equal(base, history.billed(p, [j + 1]))
    paid = history.billed(p, [j, j + 5])
    assert set(np.flatnonzero(paid & ~base)) == {j + 5, j + 6, j + 10, j + 11}
    assert not mandatory(paid)[j + 12]
    assert mandatory(base)[j + 12]


def test_getting_one_right_can_cancel_two_later_publications():
    for x in (104, 105):
        assert mandatory(history.billed(0, []))[x]
        assert not mandatory(history.billed(0, [92]))[x]


def test_a_paid_last_question_has_no_early_effect():
    paid = np.zeros(680, bool)
    paid[679] = True
    assert mandatory(paid).all()
    paid[672] = True
    assert np.flatnonzero(~mandatory(paid)).tolist() == [678, 679]


def test_all_pairs_in_last_forty_positions():
    for a, b in combinations(range(22, 62), 2):
        near = any(k <= a < b < k + 20 for k in range(22, 43))
        assert near == (b - a < 20)
        assert bool(history.sustained([a, b])) == (not near)


def test_early_pass_then_slip_is_not_recovery():
    assert history.sustained([20, 21]) == 0
    assert history.sustained([22, 41]) == 0
    assert history.sustained([22, 42]) == 20
    assert history.sustained([60, 61]) == 0


def test_overlapping_windows_are_stricter_than_endpoints(sealed):
    affected = [(i, cut) for i, cut, _, _, edges, full, _ in sealed["blind"]["edits"] if edges < full]
    assert affected == [(0, 300), (4, 560), (12, 560)]
    assert history.blind() == sealed["blind"]
    assert sealed["blind"]["required"] == [380, 401, 562, 565]


def test_prior_extract_has_an_incompatible_paid_mistake_on_every_path(sealed):
    report = history.historical(sealed["old"])
    assert report == sealed["transfer"]
    assert report["all"]["missing"] == 80
    assert report["matched"]["not_excluded"] == 5
    invalid = [*sealed["old"]]
    invalid[0] = [160, 160]
    with pytest.raises(ValueError, match="clean errors"):
        history.historical(invalid)


def test_reject_wrong_label_and_overlapping_directions():
    _, x, y = fixture()
    labels = y[1].copy()
    labels[159] ^= np.uint64(1)
    with pytest.raises(ValueError, match="alternating"):
        list(analysis.weights(x[1], labels))
    sample = x[1].copy()
    for t in range(len(sample)):
        sample[t, 2] = 10.0
    with pytest.raises(ValueError, match="direction"):
        list(analysis.weights(sample, y[1]))


def test_interval_representation_from_raw_float64():
    _, x, y = fixture()
    for s, votes in zip(independently.CUTS, analysis.weights(x[1], y[1]), strict=True):
        scalar = independently.blocks(1, s)
        for t, chosen in enumerate(scalar):
            for j, score in chosen.items():
                assert int(votes[t, j + 62]) == abs(score)


def test_conservative_ranking_including_all_ties():
    def top(values):
        return sum(sorted(values, key=lambda x: (abs(x), x), reverse=True)[:3])

    for votes in product(range(-2, 3), repeat=4):
        actual = top(votes)
        for i in range(4):
            # Omitting an old, opposing vote and promoting a new one both help.
            rest = votes[:i] + votes[i + 1 :]
            if votes[i] <= 0:
                assert top(rest) >= actual
            assert top((*rest, votes[i] + 1)) >= actual


def test_no_actual_disagreement_means_no_lower_bound():
    panel, _ = analysis.run_limits(np.zeros((1, 62, 119), dtype=np.int32))
    assert panel.tolist() == [[0, 0, 0, 0]]


def test_reject_out_of_domain_ledger(sealed):
    with pytest.raises(ValueError, match="phase bounds"):
        accounting({**sealed, "intervals": [[[-1] * 4] * 4] * 20})
    with pytest.raises(ValueError, match="matrix shape"):
        analysis.run_limits(np.ones((1, 62, 118), dtype=np.int32))


def test_joint_counterexample_and_cap(sealed):
    _, x, y = fixture()
    table, calls = analysis.run_limits(np.stack(list(analysis.weights(x[1], y[1]))))
    assert table.tolist() == sealed["intervals"][1] and calls > 0
    assert table.sum(axis=0).tolist() == [34, 34, 33, 34]
    assert np.all(table.sum(axis=0) + 217 > 248)
    accounting(sealed)


def tiny(phase, pairs, left):
    # Enumerate every possible paid subset that can help a marked pair.
    # Each extra has a paid cause and an adjacent request. The adjacent
    # one can be clipped only if it comes after the last extra ticket.
    danger = {24 + phase + 4 * j + d for j in range(pairs) for d in (0, 1)}
    slots = set(range(max(danger) - 5))
    base = {j for j in slots if j % 4 == phase}
    for k in range(left + 1):
        for extra in combinations(sorted(slots - base), k):
            q = base.union(extra)
            if sum(not ({t - 6, t - 7} & q) for t in danger) > 1:
                continue
            if all(
                t < 6
                or any(
                    cause in q and cause + 5 in q and (cause + 6 > extra[-1] or cause + 6 in q)
                    for cause in (t - 5, t - 6)
                )
                for t in extra
            ):
                return True
    return False


@pytest.mark.parametrize("pairs", (1, 2))
def test_last_available_check_clips_a_two_request_burst(pairs):
    ledgers = np.zeros((4, 62, 119), np.int32)
    for p, matrix in enumerate(ledgers):
        for j in range(pairs):
            mark = 24 + p + 4 * j
            # All compulsory misses are old votes. The initiating questions
            # are paid base dates exactly 12 steps before the marked pairs.
            for t in (mark - 12, mark, mark + 1):
                matrix[t, :62] = 900_000
    panel, _ = analysis.run_limits(ledgers)
    for p, matrix in enumerate(ledgers):
        price = 2 * pairs - 1
        assert not tiny(p, pairs, price - 1)
        assert tiny(p, pairs, price)
        # A direct witness spends the last ticket on the first request in a pair.
        base = set(range(p, 62, 4))
        boost = [j for r in range(pairs) for j in (17 + p + 4 * r, 18 + p + 4 * r)]
        for count in (price - 1, price):
            paid = base.union(boost[:count])
            losses = sum(matrix[t, 0] and not ({t - 6, t - 7} & paid) for t in range(22, 62))
            assert (losses <= 1) == (count == price)
            items = [{j - 62: int(w) * (-1 if j < 62 else 1) for j, w in enumerate(v)} for v in matrix]
            assert independently.reachable(items, p, count) == (count == price)
        assert panel[p, p] == price
