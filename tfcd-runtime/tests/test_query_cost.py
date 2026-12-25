"""Exact ternary policy counts, per-person bills and the price of one unreliable answer."""

import itertools
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_query_cost as cross
import query_cost_eval as study


@pytest.mark.parametrize("alphabet", list(study.FORMS.values()))
@pytest.mark.parametrize("width", [1, 2, 3, 4, 6, 7])
def test_both_optimizers_against_direct_count(width, alphabet):
    rng = np.random.default_rng(480311 + width)
    for case in range(3):
        scores = rng.integers(-3, 5, size=(width, 3, 6))
        scores[:, 0, :] = 0
        prices = rng.integers(0, 5, size=width)
        requirements = rng.integers(-5, 10, size=6)
        if case == 0:
            requirements[:] = -70
        if case == 1:
            requirements[:] = 200
        best = []
        for a in itertools.product(alphabet, repeat=width):
            outcomes = scores[np.arange(width), a].sum(0)
            if np.all(outcomes >= requirements):
                best.append(
                    (
                        sum(prices[j] for j, v in enumerate(a) if v == 2),
                        sum(v * 3**j for j, v in enumerate(a)),
                    )
                )
        expected = dict(count=len(best), best=list(min(best)) if best else None)
        assert study.solve(scores, prices, requirements, alphabet) == expected
        assert (
            cross.tree(
                prices.tolist(), scores.transpose(2, 0, 1).tolist(), requirements.tolist(), alphabet
            )
            == expected
        )


def events():
    result = []
    for cell in range(32):
        side = cell // 16
        # The third non-return world contains just one bad C in every cell.
        for w, truths in enumerate(((0, 1), (1,), (0,), (1, 1, 0))):
            for t, y in enumerate(truths):
                result.append(
                    [
                        0,
                        side,
                        81 + 3 * (cell % 8),
                        0,
                        (cell % 16) // 8,
                        w,
                        1,
                        0,
                        75 + t,
                        1 + side,
                        y,
                        0,
                        0,
                        1,
                        0,
                        0,
                        0,
                        8,
                        8,
                    ]
                )
    return np.array(result, dtype="u1")


def test_unknown_answers_and_missing_keys_are_not_free_tie_breakers():
    source = events()
    parts = study.partition(source)
    for name, actions in study.FORMS.items():
        x = study.solve(*parts[:3], actions)
        if name == "direct":
            assert x == {"count": 0, "best": None}
            continue
        cheapest = 2 + sum(min(actions) * 3**j for j in range(1, 16))
        assert x["count"] == len(actions) ** 15
        assert x["best"] == [len(source), cheapest]
        t = study.breakdown(parts, cheapest)
        assert t["cells"] == 32 and t["protected"] == 30 and t["passed"]
        assert t["fees"] == 224 and t["return_fees"] == 96 and t["adopted"] == 64
        assert t["gain"] == 64 and t["fragile"] == 32
        assert Fraction(*t["above"]) == Fraction(128, 3)
        assert t == cross.recount(cross.prepare([bytes(r) for r in source]), cheapest)
    assert study.hindsight(parts) == dict(by_world=[0, 0, 32, 0], additional=1, fees=33)


def test_one_row_can_clear_a_person_and_random_baseline_but_only_in_a_mixed_layer():
    data = events().tolist()
    # One new owner has one win, two losses in a mixed layer.
    for ix, y in enumerate([1, 0, 0]):
        r = data[4].copy()
        r[6] = 2
        r[9] = 3
        r[8] = 110 + ix
        r[10] = y
        data.append(r)
    value = np.asarray(data, dtype="u1")
    fixed = study.partition(value)
    actual = study.hindsight(fixed)
    assert actual == dict(by_world=[0, 0, 32, 1], additional=0, fees=33)
    alternate = cross.prepare([bytes(r) for r in value])
    assert cross.ideal(alternate, cross.recount(alternate, int("1" * 16, 3))) == actual
    value[-3, 6] = 0
    assert study.hindsight(study.partition(value))["additional"] == 1


@pytest.mark.parametrize("scenario", ["no_return", "wrong_window", "no_mixed_layer", "loss_at_return"])
def test_hindsight_refuses_insufficient_evidence(scenario):
    src = events()
    if scenario == "no_return":
        src = src[src[:, 5] != 3]
    if scenario == "wrong_window":
        src[:, 6] = 0
    if scenario == "no_mixed_layer":
        src[src[:, 5] == 3, 10] = 1
    if scenario == "loss_at_return":
        src[4:7, 10] = 0
    assert study.hindsight(study.partition(src)) is None
    groups = cross.prepare([bytes(x) for x in src])
    assert cross.ideal(groups, cross.recount(groups, int("1" * 16, 3))) is None


@pytest.mark.parametrize(
    "col,val",
    [
        (0, 1),
        (1, 1),
        (2, 102),
        (3, 19),
        (4, 1),
        (5, 2),
        (6, 0),
        (8, 135),
        (9, 7),
        (10, 1),
        (16, 3),
        (17, 11),
    ],
)
def test_decision_key_cannot_depend_on_the_answer_or_person(col, val):
    data = events()
    keys = study.partition(data)[-1]["key"].tolist()
    data[0, col] = val
    if col == 1:
        data[0, 9] = 2
    assert study.partition(data)[-1]["key"].tolist() == keys


def test_no_query_baseline_is_exact_and_persons_agree():
    s = events()
    parts = study.partition(s)
    whole = study.breakdown(parts, int("1" * 16, 3))
    assert whole["gain"] == 32
    assert whole["above"] == [0, 1] and not whole["passed"] and whole["fragile"] is None
    assert not study.breakdown(parts, 0)["passed"]
    assert whole["fees"] == 0 and sum(whole["people"]) == sum(v[3] for v in whole["by_cell"])
    invalid = events()
    invalid[0, 12] = 1
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        study.partition(invalid)
