from dataclasses import replace

import numpy as np
import pytest

from tfcd.artifacts import fixture
from tfcd.associations import HEADER, Associations, FrozenRecall
from tfcd.field import encode
from tfcd.session import AuditSession


def sample(j):
    rng = np.random.default_rng([111, j])
    body = rng.random((3, 80))
    body[:, 0] = 1.0
    return body


def advance(agent, x, reward):
    when = agent.next_tick * 1000000 + 1
    action = agent.observe(x, reward, release_ns=when, entered_ns=when, stamp_ns=when + 10)
    agent.update()
    return action


def test_binds_only_completed_positive_actions_and_misses_do_not_train():
    m, x, _ = fixture()
    session = AuditSession(m[0], guarded=True)
    bank = Associations()
    first = advance(session, x[0, 0], None)
    a, b = sample(0), sample(1)
    bank.observe(first, a, None)
    assert not bank.active and not bank.total
    with pytest.raises(ValueError):
        bank.observe(first, b, True)
    next_step = advance(session, x[0, 1], True)
    with pytest.raises(ValueError):
        bank.observe(next_step, b, None)
    bank.observe(next_step, b, True)
    assert bank.total == 1 and bank.cues(a) == (1, 1, 1, 1)
    assert np.array_equal(bank._x[0], encode(a))
    marker = advance(session, x[0, 2], False)
    with pytest.raises(ValueError):
        bank.checkpoint(session)
    bank.observe(marker, b, False)
    assert bank.total == 1 and bank.size == 1
    before = bank.checkpoint(session)
    frozen = FrozenRecall(m[0], before)
    for j in range(15):
        v = frozen.query(x[0, 500 + j], b)
        assert v.combined == v.agreed == v.without_cue == session.recall(x[0, 500 + j], 0)
    assert frozen.checkpoint() == before
    for damaged in [before[: HEADER.size], before[:-1], before[:-1] + bytes([before[-1] ^ 1])]:
        with pytest.raises(ValueError):
            FrozenRecall(m[0], damaged)
    with pytest.raises(ValueError):
        FrozenRecall(m[1], before)


def test_ties_cannot_be_broken_by_raw_slot_order_or_past_majority():
    a = Associations()
    z = encode(sample(3))
    a._insert(z, 1)
    a._insert(z, 4)
    a._insert(z, 4)
    results = a._resolve(a.cues(sample(3)), {1: 0, 4: 1})
    assert results.combined is results.agreed is results.without_cue is None
    assert results.votes == (None, None, None)
    assert a._resolve(a.cues(sample(3)), {1: 0, 4: 0}).agreed == 0
    b = Associations()
    b._insert(encode(sample(1)), 3)
    b._insert(encode(sample(2)), 6)
    two = sample(1)
    two[0] = sample(2)[0]
    v = b._resolve(b.cues(two), {3: 1, 6: 0})
    assert v.agreed == 1 and v.votes == (0, 1, 1)


def test_ward_capacity_and_corrupt_timing():
    early = sample(0)
    for merge in (False, True):
        bank = Associations(merge=merge)
        bank._insert(encode(early), 1)
        for i in range(1, 256):
            bank._insert(encode(sample(i)), 0)
        assert bank.size == 64 and bank.nbytes == 36736
        assert bank.total + bank.dropped == 256
        if merge:
            assert bank.cues(early) == (2, 2, 2, 2) and not bank.dropped
        else:
            assert bank.active == 1 and bank.dropped == 192
    m, x, _ = fixture()
    agent = AuditSession(m[0], guarded=True)
    item = advance(agent, x[0, 0], None)
    bank = Associations()
    with pytest.raises(ValueError):
        bank.observe(replace(item, detached=True), early, None)
    early[:, 7] = np.nan
    with pytest.raises(ValueError):
        bank.observe(item, early, None)
    assert bank.next_tick == 0 and bank.size == 0
