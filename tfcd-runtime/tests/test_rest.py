"""Sparse extra reasoning keeps a full history of the results it did not predict."""

from io import BytesIO
from pathlib import Path
from random import Random

import pytest

from tfcd.analogy import WEIGHT, Bank
from tfcd.intervals import changes
from tfcd.rest import DEN, Rest


@pytest.fixture()
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import rest_eval

    return rest_eval


def test_keeps_counts_when_not_using_relations(audit):
    bank = audit.ref.direct(audit.analogy_eval.teachers()[0])
    slow = Rest(bank, economy=False)
    fast = Rest(bank)
    skipped = 0
    wake = 0
    for i in range(300):
        y = i % 8
        old = fast.push(y)
        full = slow.push(y)
        assert fast.local.rows == slow.local.rows
        if old is None:
            assert i == 0 and full is None
            continue
        assert old.original == full.original
        assert sum(old.mass) == DEN
        if not old.using:
            assert old.proposal is old.assisted is old.cold is None
            assert fast.outer == old.outer and fast.inner == old.inner
            assert old.mass == tuple(v * WEIGHT * WEIGHT for v in old.original)
            skipped += 1
        if old.left == 1:
            wake += 1
            assert fast.predict().using
        if i % 13 == 0:
            assert Rest.read(fast.pack()).predict() == fast.predict()
    assert skipped > 0 and wake > 0


def test_a_break_is_not_a_wrong_answer_or_a_chance_to_wake(audit):
    model = Rest(audit.ref.direct(audit.analogy_eval.teachers()[0]))
    for i in range(300):
        model.push(i % 8)
        if model.left:
            break
    assert model.left == 15
    gate = (model.inner, model.outer)
    bank = model.local.pack()
    before = model.predict()
    assert model.push(before.tail[-1], start=True) is None
    assert model.left == 15 and (model.inner, model.outer) == gate and bank == model.local.pack()
    assert len(model.predict().tail) == 1
    p = model.predict()
    outcome = min((n for n in range(8) if p.original[n]), key=p.original.__getitem__)
    model.push(outcome)
    assert model.left in (14, 0)
    if model.left:
        p = model.predict()
        model.push(next(y for y in range(8) if p.mass[y] and p.likely != y))
    assert model.left == 0 and not model.wrong
    assert Rest.read(model.pack()).predict() == model.predict()


def test_degenerate_cycles_and_shift(audit):
    simple = bytes(i for _ in range(120) for i in (1, 1, 2, 2))
    changed = bytes(y for _ in range(15) for y in range(8) for _ in range(2))
    noise = bytes(y for y in Random(120).choices(range(8), k=160) for _ in range(2))
    seed = audit.ref.direct(audit.analogy_eval.teachers()[0])
    closed = audit.measure("repeat", simple, seed, verify=True)
    assert closed["total"]["actions"]["skipped"] == 0
    data = simple + changed * 3 + noise + simple
    out = BytesIO()
    a = audit.measure("reversal", data, seed, verify=True, record=out)
    audit.validate(a["total"])
    assert a["total"]["actions"]["alarm"] > 0
    assert a["total"]["actions"]["skipped"] > 0
    assert audit.measure("reversal", data, seed, stream=BytesIO(out.getvalue())) == a
    with pytest.raises(ValueError):
        audit.measure("reversal", data, seed, stream=BytesIO(out.getvalue()[:-10]))


def test_missing_measurement_interruption_and_equal_readings(audit):
    header = "DateTime,Temp,H,Wind,A,B,Zone 1 Power Consumption,Zone 2  Power Consumption,Zone 3 Power Consumption"
    bodies = [
        (0, 1, 1, 1),
        (1, 2, 1, 2),
        (2, 3, 0, 3),
        (3, 4, 2, 1),
        (5, 2, 0, 3),
        (6, 2, 0, 3),
        (7, 2, 0, 3),
        (8, "NaN", 0, 3),
        (9, 2, 1, 4),
        (10, 4, 3, 4),
        (11, 6, 4, 3),
    ]
    value = (
        "\n".join(
            [
                header,
                *[f"1/2/2017 {i // 6}:{(i % 6) * 10:02},0,0,0,0,0,{a},{b},{c}" for i, a, b, c in bodies],
            ]
        )
        + "\n"
    ).encode()
    module = audit.city_source
    tape, stats = module.read_rows(BytesIO(value))
    assert list(tape) == [8, 5, 5, 3, 8, 0, 0, 8, 8, 3, 3]
    assert (
        list(module.independent(BytesIO(value), tape))
        == list(changes(tape))
        == [(3, 5, True), (7, 0, True), (11, 3, True)]
    )
    assert stats["gaps"] == stats["invalid"] == 1


def test_invalid_rest_memory():
    baseline = Rest(Bank())
    baseline.push(2)
    baseline.push(1)
    snap = baseline.pack()
    for changeset in (
        dict(outer=0),
        dict(outer=False),
        dict(inner=0),
        dict(economy=False, left=5),
        dict(wrong=True),
        dict(outer=1),
        dict(left=16),
    ):
        with pytest.raises(ValueError):
            Rest.read({**snap, **changeset})
    with pytest.raises(ValueError):
        baseline.push(1)
    assert baseline.pack() == snap
