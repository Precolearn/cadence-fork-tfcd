"""Check the bounds against full binary histories, including contacts across owners."""

import sys
from collections import Counter
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_personal_limit as other
import personal_limit_scores as study


@pytest.mark.parametrize("found", [True, False])
def test_minimum_enumerates_possible_truths(found):
    words = list(product((False, True), repeat=4))
    for rows in product(((), (False,), (True,), (True, True)), repeat=4):
        marks = {j: seq for j, seq in enumerate(rows) if seq}
        if found:
            marks[4] = (True, False)
        possibilities = [
            2 * sum(y) - 4
            for y in words
            if sum(bit != y[i] for i, seq in enumerate(rows) for bit in seq) + int(found) <= 1
        ]
        book = study.Account(2 * sum(bool(s and s[0]) for s in rows) - 4, (True,) in rows)
        expected = min(possibilities)
        assert other.lower(list(range(4)), marks) == book.minimum(found) == expected


@pytest.mark.parametrize("policy", study.TESTS)
@pytest.mark.parametrize("pattern", list(product((0, 1), repeat=4)))
def test_each_failure_position_including_late_questions(policy, pattern):
    schedule = [(100 + 2 * i, p) for i, p in enumerate(pattern)]
    for truth in product((0, 1), repeat=4):
        cases = other.paths(policy, list(zip(schedule, truth, strict=True)))
        clean = study.simulate(schedule, truth, policy)[0]
        assert len(cases) == clean + 1
        for error in range(1 + clean):
            fee, picks = study.simulate(schedule, truth, policy, error)
            assert picks == [step[:3] for step in cases[-error]]
            assert fee == sum(step[1] + step[2] for step in picks)
            tally = Counter()
            for who, right, (use, _, _) in zip(pattern, truth, picks, strict=True):
                tally[who] += use * (2 * right - 1)
                assert tally.total() >= 0
                bound = study.LIMIT.get(policy)
                if bound is not None:
                    assert tally[who] >= -bound


@pytest.mark.parametrize(
    ("ticks", "persons", "truth", "error"),
    [
        ([463, 465, 466, 471], [12, 6, 10, 10], [1, 1, 0, 0], 3),
        ([227, 228, 231], [10, 6, 10], [1, 1, 0], 1),
        ([227, 228, 231], [10, 6, 10], [1, 1, 0], 2),
    ],
)
def test_one_bill_two_lost_answers(ticks, persons, truth, error):
    schedule = list(zip(ticks, persons, strict=True))

    def gains(mode, position):
        _, path = study.simulate(schedule, truth, mode, position)
        return [m[0] * (2 * y - 1) for p, m, y in zip(persons, path, truth, strict=True) if p == 10]

    clean = gains("paired", 0)
    wrong = gains("paired", error)
    assert sum(wrong) == sum(clean) - 2
    assert wrong == ([-1, -1] if error == 3 else [0, -1])
    for bound in ("one", "zero"):
        for e in range(study.simulate(schedule, truth, bound)[0] + 1):
            earned = gains(bound, e)
            assert min(sum(earned[:i]) for i in range(3)) >= -study.LIMIT[bound]


def test_anonymous_renaming_cannot_change_picks():
    trace = [(65, 2), (68, 8), (97, 2), (140, 8), (230, 3), (242, 3)]
    for rule in study.TESTS:
        for truth in product((True, False), repeat=6):
            votes, steps = study.simulate(trace, truth, rule)
            for i in range(votes + 1):
                assert study.simulate(trace, truth, rule, i) == study.simulate(
                    [(t, p + 7) for t, p in trace], truth, rule, i
                )
            assert len(steps) == len(trace)


@pytest.mark.parametrize("key", list(study.LIMIT))
def test_current_or_pending_only(key):
    visits = []

    def vote(j):
        visits.append(j)
        return True

    result = study.choose([(t + 60, t % 3) for t in range(10)], key, vote)
    for i, (take, bill, old) in enumerate(result):
        n = bill + old
        assert bill <= 2 and old <= 1
        assert take or (key == "stay" and n == 0)
        assert all(j <= i for j in visits[:n])
        assert visits[:n].count(i) == bill
        if old:
            previous = visits[1]
            assert previous < i and result[previous][:2] == (1, 0)
        del visits[:n]
    assert not visits


def test_no_unbilled_access():
    data = [(80, 1), (90, 2)]

    def pay(j):
        assert j == 0
        return True

    assert study.choose(data, "one", pay) == [(1, 2, 0), (1, 0, 0)]
    with pytest.raises(RuntimeError, match="clock"):
        study.choose([(65, 1), (65, 2)], "one", lambda _: True)
    with pytest.raises(RuntimeError, match="vote"):
        study.simulate(data, [1, 0], "one", 3)
    with pytest.raises(RuntimeError, match="input"):
        study.simulate(data, [0], "one")
    with pytest.raises(RuntimeError, match="method"):
        study.simulate(data, [0, 0], "unknown")
