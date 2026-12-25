"""An expert mixture can satisfy its score bound and miss every actual choice."""

import json
import math
import sys
from decimal import Decimal as D
from decimal import localcontext
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_weight_action as other
import weight_action_scores as study


@pytest.mark.parametrize("y,choice", list(product(range(2), repeat=2)))
def test_visible_outcome_identifies_the_winner_only_after_acting(y, choice):
    model = study.Prior()
    actions, p, _ = model.propose(60, 5)
    assert not actions[0] and p == 0.5
    assert model.accept(choice, choice == y) == y
    assert model.propose(61, 5)[0][0] == bool(y)


@pytest.mark.parametrize("spacing", [1, 2, 7, 42, 43, 100, 420])
def test_alternating_sequence(spacing):
    n = min(42, 679 // spacing + 1)
    data = study.counterexample(n, spacing)
    assert data == other.example(n, spacing)
    assert data["wins"]["clock"] == 0
    assert data["wins"]["timeout"] == (n // 2 if spacing > 42 else 0)
    assert sum(data["wins"][i] for i in ("local", "ch")) == n
    assert max(data["micro"][:2]) < 1_386_295
    if spacing == 1:
        assert min(data["micro"][4:]) > 5_200_000


def test_floating_tie_is_distinct_from_explicit_expiry():
    sequence = [(0, 1, 1, 1), (43, 1, 1, 1), (500, 1, 0, 0)]
    acts, _, _ = study.path(sequence)
    assert [a[0] for a in acts] == [False, True, True]
    assert [a[-1] for a in acts] == [False, True, False]
    assert not any(a[5] for a in acts)
    assert study.Prior().propose(500, 1)[1] == 0.5


def test_same_person_history_and_timeout():
    moves = study.path([(0, 1, 1, 1), (42, 2, 0, 0), (85, 1, 0, 0)])[0]
    assert [a[2] for a in moves] == [False, False, True]
    assert [a[5] for a in moves] == [False, True, False]
    state = study.Prior()
    state.propose(10, 1)
    state.accept(1, True)
    state.propose(53, 1)
    state.accept(0, True)
    assert state.scores[3] == (-1, 1)


def test_causality_with_wrong_receipt():
    x = [(3, 2, 0, 1), (5, 2, 1, 1)]
    actions, _, peaks = study.path(x)
    assert actions[1][0] and peaks[0] != peaks[1]
    assert study.path([(3, 2, 1, 1), (5, 2, 0, 0)])[0] == actions
    assert not study.path([(3, 2, 0, 0), (5, 2, 1, 1)])[0][1][0]


@pytest.mark.parametrize("spacing", [1, 2, 30])
def test_recount_all_short_histories(spacing):
    for bits in product([0, 1], repeat=6):
        seq = [(j * spacing, j % 3 + 1, value, value ^ (j == 2)) for j, value in enumerate(bits)]
        moves, gaps, peaks = study.path(seq)
        verify, records = other.independent(seq)
        assert verify == [(gap, list(a)) for gap, a in zip(gaps, moves, strict=True)]
        for k, top in enumerate(peaks):
            assert top == pytest.approx(other.excess(records, k + 3), abs=1e-12, rel=0)


def test_randomized_action_bound_breaks_even_in_expectation():
    # Exploratory complete binary tree. Compare only against H, since
    # exchanging the labels exchanges H and CH for a randomized prediction.
    with localcontext() as ctx:
        ctx.prec = 55
        limit = D(4).ln()
        discount = D(9) / 10
        nodes = [("", D(0), D(0))]
        for length in range(1, 12):
            grown = []
            for s, score, cost in nodes:
                prior = score * discount
                weight = 1 / (1 + (-prior / 2).exp())
                for bit in (0, 1):
                    grown.append(
                        (s + str(bit), prior + (2 * bit - 1), cost * discount + (1 - 2 * bit) * weight)
                    )
            nodes = grown
            worst = max(nodes, key=lambda v: v[2])
            assert (worst[2] > limit) == (length == 11)
        assert worst[0] == "01010100000"
        assert D("1.39828") < worst[2] < D("1.39829")
    events = [(i, 1, int(c), int(c)) for i, c in enumerate(worst[0])]
    _, _, peaks = study.path(events)
    assert peaks[0][2] == pytest.approx(float(worst[2]), rel=0, abs=1e-12)
    assert max(peaks[0][:2]) < math.log(4)


def test_single_run_is_not_the_alternating_example():
    data = [(t, 1, 1, 1) for t in range(42)]
    actions, _, peaks = study.path(data)
    assert sum(a[0] for a in actions) == 41
    assert peaks[0][-1] == 1
    assert peaks[0][-2] == 0
    assert all(not a[0] for a in study.path([(t, 1, 0, 0) for t in range(42)])[0])


def test_reject_missing_or_duplicate_results():
    model = study.Prior()
    with pytest.raises(RuntimeError, match="settlement"):
        model.accept(0, 1)
    model.propose(61, 1)
    with pytest.raises(RuntimeError, match="pending"):
        model.propose(62, 1)
    model.accept(0, 1)
    with pytest.raises(RuntimeError, match="ordering"):
        model.propose(61, 1)
    with pytest.raises(RuntimeError, match="binary"):
        study.path([(0, 1, 2, 0)])


def test_released_trace_has_separate_decisions_by_loss():
    evidence = json.loads((study.ROOT / "research/evidence/weight-action.json").read_bytes())
    assert evidence["alternate"] == other.example(42, 1)
    assert evidence["spaced"] == other.example(4, 100)
    pages = [panel for case in evidence["panels"].values() for panel in case.values()]
    assert len(pages) == 12
    assert sum(p["events"] for p in pages) == 114035
    assert sum(p["diagnostic"]["float_ties"] for p in pages) == 63
    assert sum(p["diagnostic"]["reported"]["above"][4] for p in pages) == 343
    for panel in pages:
        assert panel["diagnostic"]["reported"]["above"][:2] == [0, 0]
        assert panel["methods"]["ch"]["worlds"]["return"][3] == panel["required"]
        assert panel["methods"]["clock"]["worlds"]["return"][3] < panel["required"]
        for method in panel["methods"].values():
            assert sum(r[0] for r in method["worlds"].values()) == panel["events"]
            assert (
                sum(method["personal"])
                == sum(r[2] for r in method["periods"])
                == method["worlds"]["return"][3]
            )
            assert not method["passed"]
