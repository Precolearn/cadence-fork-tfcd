"""Compare the compressed confirmation problem to literal raw-vote execution."""

import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_query_confirmation as check
import query_confirmation_eval as study
from query_tolerance_eval import batch


def event(n, which, truth, key):
    return [0, 0, 129, which, 0, 3, 1, 0, 60 + n, 1, truth, key % 2, 0, 1, (key // 2) % 2, 0, 0, 8, 8]


def data():
    return [
        event(t, p, y, k)
        for t, (p, y, k) in enumerate(((0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 1, 0), (1, 0, 0), (1, 1, 2)))
    ]


@pytest.mark.parametrize("method", study.VARIANTS)
@pytest.mark.parametrize("truth", [True, False])
def test_first_or_second_response_is_the_only_possible_single_fault(method, truth):
    for bad in range(4):
        bit, count = check.answer(method, truth, bad)
        if method == "majority":
            assert bit == truth
            assert count == 2 + int(bad in (1, 2))
        else:
            assert bit == (truth and bad not in (1, 2))
            assert count == 1 + int(truth ^ (bad == 1))


def brute(records, actions, method, mode):
    possibilities = []
    for p in (0, 1):
        paths = []
        for error in [None, *[(t, b) for t, row in enumerate(records) if row[3] == p for b in (1, 2)]]:
            change = used = cost = 0
            for t, row in enumerate(records):
                if row[3] != p:
                    continue
                answer = row[10]
                action = actions[row[11] + 2 * row[14]]
                if action == 2:
                    one = answer ^ (error == (t, 1))
                    two = answer ^ (error == (t, 2))
                    if method == "majority":
                        cost += 2 + int(one != two)
                        borrow = (one + two + answer) >= 2
                    else:
                        cost += 1 + one
                        borrow = one and two
                else:
                    borrow = action == 1
                used += int(borrow)
                change += (2 * answer - 1) * int(borrow)
            paths.append((error is not None, cost, change, used))
        possibilities.append(paths)
    count = {"clean": 0, "single": 1, "stream": 2}[mode]
    rate = Fraction(sum(2 * r[10] - 1 for r in records), len(records))
    outcomes = []
    for pair in product(*possibilities):
        wrong, bills, diff, adopt = zip(*pair, strict=True)
        if sum(wrong) <= count:
            outcomes.append((sum(bills), max(bills), sum(diff), sum(diff) - rate * sum(adopt)))
    cols = list(zip(*outcomes, strict=True))
    return max(cols[0]), max(cols[1]), min(cols[2]), min(cols[3])


@pytest.mark.parametrize("method", study.VARIANTS)
def test_every_price_and_gain_matches_exhaustive_first_and_second_faults(method):
    raw = data()
    pre = study.costed(batch(np.array(raw, dtype="u1")), method)
    independent = check.prepare_stage(list(map(bytes, raw)))
    for actions in product(study.VARIANTS[method], repeat=3):
        code = sum(x * 3**j for j, x in enumerate(actions))
        score = study.outcome(pre, code, method)
        assert score == check.tally(independent, code, method)
        for i, mode in enumerate(study.BUDGETS):
            paid, peak, gain, edge = brute(raw, actions, method, mode)
            r = score["risk"][mode]
            assert r["guaranteed"] == gain
            assert Fraction(*r["above"]) == edge
            assert (score["max_votes"][i], score["peak"][i]) == (paid, peak)


def test_restore_multiple_paths_from_keys_and_reject_an_incorrect_witness():
    rows = data()
    stage = study.costed(batch(np.array(rows, dtype="u1")), "confirm")
    proof = dict(best=None, necessary=0, cuts=[[0, 190, [0, 3]]])
    (spec,) = study.compressed(proof, [stage], "stream")["masks"]
    independent = check.prepare_stage(list(map(bytes, rows)))
    assert check.expand(spec, [independent], "confirm", "stream") == proof["cuts"][0]
    for replacement in (0, 1 << 16):
        with pytest.raises(ValueError, match="mask"):
            check.expand([*spec[:2], replacement, *spec[3:]], [independent], "confirm", "stream")
    with pytest.raises(ValueError, match="position list"):
        check.expand(spec, [independent], "majority", "stream")
    with pytest.raises(ValueError, match="position list"):
        check.expand(spec, [independent], "confirm", "single")
    with pytest.raises(ValueError, match="position list"):
        check.expand([*spec[:-1], "1" * 64], [independent], "confirm", "stream")


def test_removing_direct_adoption_preserves_all_charged_positions():
    rows = data()
    stage = study.costed(batch(np.array(rows, dtype="u1")), "confirm")
    for code in range(27):
        alt = study.without_borrow(code)
        original = study.outcome(stage, code, "confirm")
        other = study.outcome(stage, alt, "no_direct")
        assert other["direct"] == 0 and other["direct_gain"] == 0
        assert other["max_votes"] == original["max_votes"]
        assert other["screened_gain"] == original["screened_gain"]
        assert check.table(alt) == [x if x == 2 else 0 for x in check.table(code)]
