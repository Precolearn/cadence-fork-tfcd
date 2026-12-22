"""Separate discovery, later tests, imported guesses and statements backed by evidence."""

from pathlib import Path
from random import Random

import pytest

from tfcd.motifs import Motifs, concrete, relation, token
from tfcd.patterns import SHAPES, shape


def example(model, count, *, back=True):
    i = count % 3
    assert model.push(i, start=True).prediction is None
    model.push(i + 1)
    return model.push(i if back else i + 2)


def test_must_confirm_after_proposal_then_suspend_and_withdraw():
    m = Motifs()
    for count in range(8):
        result = example(m, count)
        assert result.prediction is None and not m.qualified()
    assert result.changes == (("ABA", "proposed", "ABA", 0, 0),)
    assert m.rows["AB"].witnesses == (token((0, 1, 0)), token((1, 2, 1)))
    assert m.rows["AB"].tests == ()
    for count in range(4):
        result = example(m, count)
        assert result.prediction is None
        m = Motifs.read(m.pack())
    assert m.qualified() == ("ABA",)
    miss = example(m, 0, back=False)
    assert (miss.prediction, miss.actual) == ("ABA", "ABC")
    assert miss.changes == (("ABA", "suspended", "ABC", 5, 4),)
    assert not m.qualified()
    assert example(m, 0, back=False).prediction is None
    last = example(m, 1, back=False)
    assert last.changes == (("ABA", "withdrawn", "ABC", 7, 4),)
    assert not m.rows
    assert Motifs.read(m.pack()).pack() == m.pack()
    for i in range(7):
        assert not example(m, i, back=False).changes
    assert example(m, 7, back=False).changes[0].name == "ABC"


def test_single_binding_is_not_discovery_and_import_starts_unqualified():
    m = Motifs()
    for _ in range(32):
        assert not example(m, 0).changes
    assert len(m.rows["AB"].cases) == 16 and not m.qualified()
    imported = Motifs(imported=("ABA",))
    assert not imported.qualified()
    for i in range(4):
        assert example(imported, i).prediction is None
    assert imported.qualified() == ("ABA",)
    assert not imported.rows["AB"].witnesses
    assert Motifs.read(imported.pack()).qualified() == ("ABA",)
    with pytest.raises(ValueError):
        Motifs(imported=("ABC", "ABA"))


def test_resolution_of_all_bindings_and_reference_equivalence(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import motif_reference as ref

    from tfcd.intervals import Event

    for order in SHAPES:
        states = tuple(ord(s) - 65 for s in order)
        assert concrete(token(states), len(states)) == states
        prefix = states[:-1]
        expected = tuple(y for y in range(8) if y != prefix[-1] and shape((*prefix, y)) == order)
        assert relation(prefix, order) == expected
    with pytest.raises(ValueError):
        relation((2, 2), "ABC")
    seed = Random(190)
    model = Motifs(imported=("ABC", "ABCA"))
    baseline = ref.Reference(model.imported)
    for i in range(700):
        y = seed.randrange(8)
        cut = not i % 101 or y == model.tail[-1]
        item = Event(i + 1, y, cut)
        a = model.push(y, start=cut)
        baseline.step(model, item, a.prediction, a.changes)
        if i % 23 == 0:
            assert Motifs.read(model.pack()).predict() == model.predict()


def test_cannot_promote_on_invented_witness_or_corrupt_checkpoint():
    m = Motifs()
    for i in range(9):
        example(m, i)
    assert not m.qualified()
    data = m.pack()
    for j, v in ((0, [0] * 8), (1, "ABC"), (2, 0), (3, [8, 8]), (4, 6), (5, 200)):
        state = m.pack()
        state["rows"]["AB"][j] = v
        with pytest.raises(ValueError):
            Motifs.read(state)
    for y, start in [(True, False), (8, False), (-1, True), (m.tail[-1], False), (3, 0)]:
        with pytest.raises(ValueError):
            m.push(y, start=start)
    assert m.pack() == data
