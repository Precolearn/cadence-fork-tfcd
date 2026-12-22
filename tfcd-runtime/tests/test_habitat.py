"""Resource conservation, credit assignment, and replay of learned preferences."""

import json
from dataclasses import replace

import numpy as np
import pytest

from tfcd.camp import Camp, Visit
from tfcd.comparisons import Pair
from tfcd.habitat import ARCHIVES, CAP, INITIAL, RESERVE, Idea, Preference, Term, choose, split
from tfcd.invention import ANY, SIZE, counts
from tfcd.orchard import Site, condition, reward, room, sample, wear


def simple_path():
    return (Site((0, 1), (3,), ((0, 0), (0, 1))), Site((1, 0), (1,), ((0, 0), (1, 0))))


def alike():
    return Pair((5,) * 25, (5,) * 25)


def full():
    camp = Camp(201)
    p = sample(201, 0, "track")[0]
    a = choose(camp.preference, (p,), (1, 1), camp.level)
    return camp.finish(a, p, simple_path(), 1, 10)


def test_fixed_costs_tie_and_refusal_to_move_below_reserve():
    camp = Camp(201)
    p = alike()
    choice = choose(camp.preference, (p,), (1, 1), camp.level)
    assert choice.consensus and choice.votes == (64, 0, 0)
    assert reward(3, p, 1) == reward(4, p, 2) == 4
    assert choice.side == 1
    assert camp.level == INITIAL
    with pytest.raises(ValueError):
        camp.rest()
    after = camp.finish(choice, p, simple_path(), 1, 4)
    assert after.level == INITIAL and after.spent == 4 and after.total == 4
    assert after.ties == 1 and not after.spill and not after.hits
    assert after.preference.active.mask == ANY
    assert after.preference.active.support == 1
    assert Camp.read(after.pack(), 1) == after
    with pytest.raises(ValueError):
        after.finish(choice, p, simple_path(), 1, 4)
    with pytest.raises(ValueError):
        choose(camp.preference, (p,), (1, 1), RESERVE - 1)
    with pytest.raises(ValueError):
        replace(camp, level=1).finish(choice, p, simple_path(), 1, 4)
    assert replace(camp, level=1).rest().level == 5
    for invalid in [False, 1, 7, 12]:
        with pytest.raises(ValueError):
            camp.preference.observe(p, 1, invalid, 1)


def test_sparse_matches_dense_for_arbitrary_grammar_masks_and_domains():
    rng = np.random.default_rng(17)
    for i in range(48):
        available = sample(203, i, room(i))
        assert len(available) == 4
        p = available[0]
        held = sample(203, i, room(i), held=True)[0]
        assert held.identity not in {s.identity for s in available}
        for k in (1, 2, 7, 12, 13, 64):
            mask = sum(1 << int(j) for j in rng.choice(SIZE, size=k, replace=False))
            assert split(p, mask) == tuple(m & mask for m in counts(p))
            state = Preference(active=Idea(mask))
            costs = (i % 7 + 1, i % 5 + 1)
            a = choose(state, available, costs, INITIAL)
            b = choose(state, available, costs, INITIAL, policy="dense")
            assert a == replace(b, examined=a.examined, dense=a.dense)
        assert 0 <= condition(203, i) < 8
    available, held = wear()
    assert [len(available), len(held)] == [225, 60]
    assert set(available).isdisjoint(held)


def test_recall_requires_unambiguous_support_and_does_not_constrain_fresh_evidence():
    unique = Term(1, 8, Idea(mask=1, support=8))
    history = Preference(Idea(3, 1), (unique,), 1, 1)
    assert history.recall() is None
    twice = replace(history, active=Idea(3, 2))
    assert twice.recall() == unique and twice.focus("active") == 1
    assert twice.focus("forget") == 3
    ambiguous = replace(twice, memories=(unique, Term(2, 20, Idea(mask=2, support=9))))
    assert ambiguous.recall() is None
    p = sample(202, 1, "track")[0]
    assert split(p, 3)[0] == 0
    win = 1 if split(p, 2)[1] else 2
    changed = twice.observe(p, win, 10, 12)
    assert changed.active.mask == 2 and changed.recall() is None
    assert changed.changes == twice.changes
    bad = Preference().observe(alike(), 1, 10, 1)
    assert not bad.active.support and bad.active.mask == ANY


def test_many_changes_retain_only_a_small_bank_and_validate_each_witness():
    pref = Preference()
    for i in range(400):
        p = sample(219, i, "track")[i % 4]
        gain = reward((i // 20) % 8, p, 1)
        pref = pref.observe(p, 1, gain, i + 1)
        assert len(pref.memories) <= ARCHIVES
        assert len(pref.active.evidence) <= CAP
    assert pref.serial > ARCHIVES and len(pref.memories) == ARCHIVES
    data = json.loads(json.dumps(pref.pack()))
    assert Preference.read(data, 400) == pref
    data[1][0][2][2] = "0"
    with pytest.raises(ValueError):
        Preference.read(data, 400)
    data = pref.pack()
    data[1][0][0] = data[1][1][0]
    with pytest.raises(ValueError):
        Preference.read(data, 400)
    data = pref.pack()
    data[0][0] = 401
    with pytest.raises(ValueError):
        Preference.read(data, 400)


def test_visit_and_cumulative_ledger_cannot_disagree():
    camp = full()
    assert camp.hits == 1
    assert Camp.read(camp.pack(), 1) == camp
    original = camp.visits[0]
    for field in (0, 1, 3, 5, 7, 8, 9):
        row = original.pack()
        row[field] = None
        with pytest.raises(ValueError):
            Visit.read(row)
    for kind in (
        "votes",
        "path",
        "after",
        "known",
        "income",
        "effort",
        "test",
        "source",
        "side",
        "time",
        "signal",
    ):
        data = camp.pack()
        row = data[2][0]
        if kind == "votes":
            row[2][2][0] += 1
        if kind == "path":
            row[4][0][1][-1] = row[4][0][1][0]
        if kind == "after":
            row[8] += 1
        if kind == "known":
            row[7] = 1
        if kind == "income":
            data[0][4] += 10
        if kind == "effort":
            data[0][5] -= 1
        if kind == "test":
            data[0][10] -= 1
        if kind == "source":
            data[1][0][2] = "0"
        if kind == "side":
            row[2][1] = True
        if kind == "time":
            row[1] += 1
        if kind == "signal":
            row[3] = Pair((1,) * 24, (2,) * 24).pack()
        with pytest.raises(ValueError):
            Camp.read(data, 1)
