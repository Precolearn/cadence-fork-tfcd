import hashlib

import numpy as np
import pytest

from tfcd.artifacts import fixture
from tfcd.associations import Associations
from tfcd.second_look import PAIR, Decision, SecondLook, angular, combined
from tfcd.session import AuditSession


def train(*, alias=False, both=False):
    m, x, y = fixture()
    agent = AuditSession(m[0], guarded=True)
    first, other = Associations(), Associations()
    raw = np.random.default_rng(89).normal(size=(60, 3, 125, 3))
    samples = [angular(d) for d in raw]
    reward = None
    for t in range(300):
        when = t * 1000000 + 1
        v = agent.observe(x[0, t], reward, release_ns=when, entered_ns=when, stamp_ns=when + 10)
        agent.update()
        first.observe(v, samples[0 if alias else t // 5], reward)
        other.observe(v, samples[0 if both else t // 5], reward)
        reward = bool(v.action == y[0, t])
    return m, x[0, 560], samples[1], agent, first, other


def test_auxiliary_callback_is_lazy_and_snapshot_is_bound_to_founder():
    m, x, body, agent, first, other = train()
    raw = combined(agent, first, other)
    assert len(raw) < len(first.checkpoint(agent)) + len(other.checkpoint(agent)) - 39000
    r = SecondLook(m[0], raw)
    assert r.conflicts == (False, False)
    assert r.query(x, body, lambda: pytest.fail("not needed")) == Decision(
        agent.recall(x, 0), False, False
    )
    assert r.checkpoint() == raw
    with pytest.raises(ValueError):
        combined(agent, first, first)
    with pytest.raises(ValueError):
        SecondLook(m[1], raw)
    malformed = PAIR.pack(b"AL01", 0, 1) + raw[32 + PAIR.size :]
    for damaged in (raw[:-1], b"A" * 32 + raw[32:], hashlib.sha256(malformed).digest() + malformed):
        with pytest.raises(ValueError):
            SecondLook(m[0], damaged)


@pytest.mark.parametrize("both", [False, True])
def test_conflict_is_not_resolved_by_the_first_site_or_a_missing_sensor(both):
    m, x, body, agent, first, other = train(alias=True, both=both)
    raw = combined(agent, first, other)
    r = SecondLook(m[0], raw)
    assert r.conflicts == (True, both)
    assert r.query(x, body, lambda: None) == Decision(None, True, False)
    requests = []

    def extra():
        requests.append(1)
        return body

    decision = r.query(x, body, extra)
    assert decision == Decision(None if both else agent.recall(x, 0), True, True)
    assert requests == [1] and r.checkpoint() == raw


def test_gyro_is_finite_and_shape_checked_before_lookup():
    assert angular(np.zeros((3, 125, 3))).shape == (3, 80)
    for bad in (np.zeros((125, 3)), np.full((3, 125, 3), np.nan), np.full((3, 125, 3), 65.0)):
        with pytest.raises(ValueError):
            angular(bad)
