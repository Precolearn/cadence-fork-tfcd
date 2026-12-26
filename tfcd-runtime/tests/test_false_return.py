"""False reports have two paths to the decision. Only true outcomes can score it."""

import json
import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_false_return as oracle
import false_return_scores as run


def play(n, truth, flip, method, offer=None):
    gaps = (1 << n) - 1 if offer is None else offer
    reported = truth ^ flip
    calls = []

    def reveal(bit):
        calls.append(bit)
        return bit & truth

    actual = run.decide(n, gaps, reported, reveal, method)
    expected = oracle.replay(n, gaps, truth, reported, method)
    assert actual == expected[:3]
    assert sum(calls) == actual[1] | actual[2] and len(calls) == len(set(calls))
    net, low = run.value(actual[0], truth)
    assert (low, net) == expected[3:]
    if method not in run.RAW:
        assert low >= -run.FLOOR[method]
    return actual, low


@pytest.mark.parametrize("method", run.FLOOR)
def test_one_wrong_receipt_can_move_the_ledger_only_after_maturity(method):
    n = 7
    for y in range(1 << n):
        original = play(n, y, 0, method)[0]
        for j in range(n):
            curr, _ = play(n, y, 1 << j, method)
            prefix = (1 << (j + 5)) - 1
            for old, new in zip(original[:2], curr[:2], strict=True):
                assert not (old ^ new) & prefix
            if method == "safe":
                assert curr[0].bit_count() == 1


@pytest.mark.parametrize("method", run.FLOOR)
def test_gaps_and_retrospective_timing(method):
    n = 13
    for y, offer in product((0, 1, 5, 18, 36, 273, 5246, 8191), (0, 1, 8, 31, 256, 513, 2750, 8191)):
        for j in range(n + 1):
            play(n, y, (1 << j) >> 1, method, offer)
    assert play(5, 1, 0, method)[0][2] == 0


@pytest.mark.parametrize("mode,length,floor", [("first", 6, -2), ("line", 7, -3)])
def test_false_first_win(mode, length, floor):
    assert play(length, 0, 1, mode)[1] == floor
    assert play(length - 1, 0, 1, mode)[1] == floor + 1


def test_retrospective_report_does_not_rewrite_the_initial_answer():
    assert play(6, 0, 1, "positive")[0] == (1, 0, 1)
    assert play(6, 1, 1, "positive")[0] == (1, 0, 0)
    assert play(6, 1, 1, "review")[0] == (33, 0, 1)
    assert play(6, 0, 0, "pre")[0] == (0, 1, 0)


def test_confirmed_bad_report_releases_the_amount_previously_reserved():
    # First gain is known. The second is reported correctly but must be held
    # unless the ordinary report of the first verified gain reveals the fault.
    assert play(7, 3, 0, "pre")[0] == (3, 1, 0)
    assert play(7, 3, 1, "pre")[0] == (67, 1, 0)
    assert play(7, 3, 2, "pre")[0] == (3, 1, 0)


@pytest.mark.parametrize("length", [21, 25, 56, 104])
def test_prefix_ranking_uses_no_future_answers(length):
    def bits(s):
        return [(j + s + (j // (s + 1))) % 2 for j in range(length)]

    y = bits(2)
    opts = [bits(i) for i in (0, 1, 3, 4, 8)]
    offers = run.proposals(y, opts)
    assert offers == oracle.rebuild(length, run.packed(y), list(map(run.packed, opts)))
    assert offers[-5:] == [offers[0]] * 5
    for j in range(length):
        prefix = (1 << max(j + 5 - 20, 0)) - 1
        assert not (offers[j + 1] ^ offers[0]) & prefix


def test_release_and_restart_when_two_units_are_available():
    assert play(41, (1 << 41) - 1, 0, "two")[0][0].bit_count() == 33
    assert play(41, (1 << 41) - 1, 0, "safe")[0][0] == 1


def test_clean_and_corrupted_results_are_both_bound():
    report = json.loads((run.ROOT / "research/evidence/false-return.json").read_bytes())
    assert report["protocol"] == run.PLAN and report["primary"] == "safe"
    assert report["allowances"] == run.FLOOR and report["fields"] == run.FIELDS
    for label in ("native/draw", "native/file", "dual64/draw", "dual64/file"):
        rows = [cell[label] for cell in report["cells"].values()]
        assert sum(r["info"]["cases"] for r in rows) == 165360
        for row in rows:
            for key, entry in row["methods"].items():
                assert entry[1] <= entry[0] and entry[5] <= entry[6] and entry[8] <= entry[7]
                assert entry[9] >= entry[10] >= 0
                if key not in run.RAW:
                    assert entry[3] == 0
    witness = report["cells"]["repeat/fixed"]["native/file"]["examples"]["first"]
    assert witness == [16, 24, 15, 61, 37]
