"""Cases in which an extra read should (or must not) affect the decision."""

from itertools import product

import pytest

from tfcd.alignment import BANK, calibrate
from tfcd.detail import decide
from tfcd.order_recall import Recall, order_by_link
from tfcd.scene_rules import LARGER, SMALLER, Guide, Meaning
from tfcd.tiles import Sight, Tile


def query(rank=3, big=True, count=3, contact=0):
    guide = Guide(
        {0: Meaning(contact=contact), 1: Meaning(relative=LARGER if big else SMALLER), 2: Meaning(hue=2)},
        (1, 2, 3, 4),
        (0,),
        1,
    )
    view = Sight((0, 1, 2), 30, 0, (*(Tile(i, rank, i % 3, 2) for i in range(count)), Tile(11, 4, 0, 0)))
    return guide, view


def test_actual_duration_is_explicit_and_local():
    guide, view = query()
    original = guide.predict(view)
    assert original.status == "ambiguous"
    read = []

    def meter(i):
        assert i != 11
        read.append(i)
        return (5, 7, 6)[i]

    a = decide(guide, view, meter, limit=2)
    assert a.reason == "budget" and a.answer == original and read == [0, 1]
    read.clear()
    b = decide(guide, view, meter)
    assert b.answer.cell == 1 and b.answer.actions and read == [0, 1, 2]
    assert b.evidence == ((0, 5), (1, 7), (2, 6)) and b.reason == "precise"
    assert guide.predict(view) == original


def test_no_read_when_known_or_no_intent():
    def fail(i):
        pytest.fail("unnecessary read")

    assert decide(*query(1), fail).reason == "constant"
    assert decide(*query(count=1), fail).answer.cell == 0
    assert decide(*query(contact=1), fail).reason == "unsupported"
    g, v = query()
    assert decide(g, v._replace(words=(3,)), fail).answer.status == "unknown"
    assert decide(g, v._replace(words=(0, 2)), fail).reason == "unsupported"


@pytest.mark.parametrize("ordered", (True, False))
def test_all_triples_in_all_four_bands(ordered):
    for rank, values in enumerate(((2,), (3, 4), range(5, 9), (9, 11, 19, 1000)), 1):
        g, v = query(rank, ordered)
        for events in product(values, repeat=3):
            best = (max if ordered else min)(events)
            right = events.index(best) if events.count(best) == 1 else None
            out = decide(g, v, events.__getitem__)
            assert out.answer.cell == right
            assert (out.answer.actions is None) == (right is None)
            assert len(out.evidence) == len(set(out.evidence))
            if out.reason == "early":
                assert right is None and len(out.evidence) == 2
            for k in range(3):
                limited = decide(g, v, events.__getitem__, limit=k)
                assert len(limited.evidence) <= k
                assert limited.answer.cell is None


def test_a_pair_at_max_of_an_open_interval_cannot_stop():
    g, v = query(4)
    trial = decide(g, v, (80, 80, 81).__getitem__)
    assert trial.answer.cell == 2 and len(trial.evidence) == 3


@pytest.mark.parametrize("bad", (1, 4, 9, -1, 5.0, True, None))
def test_disagreement_rejected(bad):
    with pytest.raises(ValueError):
        decide(*query(), lambda i: bad)
    with pytest.raises(ValueError):
        decide(*query(), lambda i: 5, limit=True)


def test_sparse_calibration_and_exact_inverse():
    anchors = {2: (0, 0), 7: (0, 0), 12: (1, 1), 17: (1, 2), 20: (2, 3)}
    all_pairs = tuple(Tile(3 * y + x, 2, x, y) for y, x in product(range(4), range(3)))
    for p in BANK:

        def observe(i, p=p):
            return p.apply(anchors[i])

        for name, n in (("fixed", 4), ("skip", 3), ("active", 3)):
            solved = calibrate(anchors, observe, name)
            assert solved.remaining == 1 and solved.result == p
            assert len(solved.history) == n
            mapped = tuple(Tile(t.cell, t.rank, *p.apply((t.form, t.hue))) for t in all_pairs)
            assert solved.result.recover(mapped) == all_pairs
    assert len(BANK) == len(set(BANK)) == 144


def test_missing_references_and_impossible_pairs():
    anchors = {3: (0, 0), 9: (1, 1), 15: (2, 2), 21: (0, 3)}
    assert calibrate({}, lambda i: (0, 0)).result is None
    no_read = calibrate(anchors, lambda i: None)
    assert no_read.result is None and no_read.remaining == 144 and len(no_read.history) == 4
    part = calibrate(anchors, lambda i: anchors[i] if i in (3, 15) else None)
    assert part.result is None and part.remaining == 2
    opposed = calibrate(anchors, lambda i: (0, 1))
    assert opposed.remaining == 0 and opposed.result is None
    with pytest.raises(ValueError):
        calibrate(anchors, lambda i: (0, True))
    with pytest.raises(ValueError):
        calibrate({-1: (0, 0)}, lambda i: (0, 0))


def test_reaching_one_hypothesis_is_not_a_consistency_check():
    anchors = {0: (0, 0), 1: (1, 1), 2: (2, 2), 3: (0, 3)}

    def faulty(i):
        return (1, 3) if i == 3 else anchors[i]

    assert calibrate(anchors, faulty).result == BANK[0]
    out = calibrate(anchors, faulty, verify=True)
    assert out.result is None and len(out.history) == 4


class Direction:
    def orientation(self, link):
        return {(2,): False, (3,): True}.get(link)


def test_direction_selects_both_records_before_reading():
    reads = []

    def access(idx):
        reads.append(idx)
        return {1: (2, 20), 4: (20, 28), 11: (19, 24)}[idx]

    for status, link, a, b in (
        ("unknown", (), 1, 4),
        ("same", (3,), 1, 1),
        ("unresolved", (2,), None, 1),
    ):
        assert order_by_link(Direction(), link, a, b, access).status == status
    assert not reads
    assert order_by_link(Direction(), (3,), 1, 4, access) == Recall("ok", (4, 1), (28, 20), False)
    assert reads == [4, 1]
    assert order_by_link(Direction(), (2,), 1, 4, access) == Recall("ok", (1, 4), (20, 28), True)
    assert reads == [4, 1, 1, 4]
    assert order_by_link(Direction(), (2,), 1, 11, access) == Recall("overlap", (), (), None)
    for pair in ((1, 2), (1, True), (6, 5), (1.0, 3)):
        with pytest.raises(ValueError):
            order_by_link(Direction(), (2,), 1, 4, lambda i, p=pair: p)
    with pytest.raises(ValueError):
        order_by_link(Direction(), (2,), True, 4, access)
