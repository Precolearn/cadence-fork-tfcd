"""Exhaust small robust decisions and check the decision-independent error certificates."""

import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_query_tolerance as audit
import check_query_veto as veto
import query_tolerance_eval as study


def record(cell, step, actual, key, world=3, model=0):
    side = cell // 16
    return [
        0,
        side,
        9 + 3 * (cell % 8),
        model,
        (cell // 8) % 2,
        world,
        1,
        0,
        60 + step,
        1 + side,
        actual,
        key & 1,
        0,
        1,
        (key >> 1) & 1,
        (key >> 2) & 1,
        1,
        8,
        9 if key > 7 else 8,
    ]


def small():
    return [
        record(0, i, label, key, model=i // 3)
        for i, (key, label) in enumerate([(0, 1), (1, 1), (2, 0), (0, 0), (2, 1), (2, 1)])
    ]


def possible(paid, rows, mode):
    for mask in product((0, 1), repeat=len(paid)):
        errors = {i for i, b in zip(paid, mask, strict=True) if b}
        if mode == "clean" and errors:
            continue
        if mode == "single" and len(errors) > 1:
            continue
        if len({tuple(rows[i][1:6]) for i in errors}) < len(errors):
            continue
        yield errors


@pytest.mark.parametrize("mode", study.BUDGETS)
def test_weight_and_raw_gains_against_every_permitted_mistake(mode):
    records = small()
    data = study.batch(np.asarray(records, dtype="u1"))
    other = audit.make(list(map(bytes, records)))
    signs = [2 * r[10] - 1 for r in records]
    mean = Fraction(sum(signs), len(signs))
    for choices in product(range(3), repeat=3):
        code = sum(k * 3**i for i, k in enumerate(choices))
        actions = [choices[r[11] + 2 * r[14]] for r in records]
        paid = [i for i, k in enumerate(actions) if k == 2]
        gains = []
        surplus = []
        for bad in possible(paid, records, mode):
            use = [
                v
                for i, v in enumerate(signs)
                if actions[i] == 1 or (actions[i] == 2 and ((v > 0) != (i in bad)))
            ]
            gains.append(sum(use))
            surplus.append(sum((d - mean for d in use), Fraction()))
        view, _ = study.examine(data, code, mode)
        assert view == audit.evaluate(other, code, mode)
        assert view["guaranteed"] == min(gains)
        assert Fraction(*view["above"]) == min(surplus)
        assert view["fees"] == len(paid)


def sample(harm, negatives=1):
    rows = []
    for i in range(32):
        rows.extend(record(i, t, truth, 0) for t, truth in enumerate([1, 1] + [0] * negatives))
        if harm:
            rows.append(record(i, 3, 0, 0, world=0))
    return np.asarray(rows, dtype="u1")


@pytest.mark.parametrize("mode", study.BUDGETS)
@pytest.mark.parametrize("harm", [False, True])
@pytest.mark.parametrize("negatives", [1, 2])
def test_cheapest_robust_table_or_its_impossibility(mode, harm, negatives):
    rows = sample(harm, negatives)
    stage = audit.make(list(map(bytes, rows)))
    choice = study.minimize([study.batch(rows)], mode)
    # One error per path can erase every avoided C mistake when there is
    # just one such mistake in each layer, tying the matched random reference.
    blocked = (harm and mode != "clean") or (negatives == 1 and mode == "stream")
    expected = None if blocked else [len(rows), 2]
    assert choice["best"] == expected
    assert audit.confirm([stage], choice, mode) == (expected[1] if expected else None)
    if not expected:
        with pytest.raises(ValueError, match="bound"):
            audit.confirm([stage], {**choice, "cuts": []}, mode)


def test_stream_allowance_cannot_be_spent_twice_on_the_same_path():
    stage = audit.make(list(map(bytes, small())))
    with pytest.raises(ValueError, match="repeat error"):
        audit.constrain([0, 190, [0, 1]], [stage], "stream")
    with pytest.raises(ValueError, match="single error"):
        audit.constrain([0, 190, [0, 3]], [stage], "single")
    with pytest.raises(ValueError, match="irrelevant"):
        audit.constrain([0, 0, [0]], [stage], "single")
    with pytest.raises(ValueError, match="location"):
        audit.constrain([0, 0, [-1]], [stage], "single")
    with pytest.raises(ValueError, match="batch"):
        audit.constrain([0, 190, [1]], [stage], "clean")


def test_witness_needs_both_a_losing_singleton_and_a_gap():
    good = list(map(bytes, sample(True)))
    v = veto.proof(good)
    assert v["key"] == 0 and v["count"] == 1 and v["maximum"] == 0 and v["target"] == 32
    healthy = list(map(bytes, sample(False)))
    with pytest.raises(ValueError, match="obstruction"):
        veto.proof(healthy)
    with pytest.raises(ValueError, match="obstruction"):
        veto.proof([*healthy, bytes(record(0, 0, 0, 2, world=0))])


def test_enforce_the_original_draw_limit_unless_a_new_interval_is_supplied():
    late = small()[0]
    late[2] = 128
    with pytest.raises(ValueError, match="sample"):
        audit.prepare([bytes(late)])
    assert audit.make([bytes(late)])[0][0][1] == 7
    late[2] = 129
    with pytest.raises(ValueError, match="sample"):
        audit.make([bytes(late)])
