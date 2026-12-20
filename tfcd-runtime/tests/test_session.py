from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tfcd.session import AuditSession


def observe(agent, x, t, *, last=True, lag=0):
    return agent.observe(x, last, release_ns=t, entered_ns=t + 1, stamp_ns=t + 1 + lag)


def test_strict_previous_and_qualification(packed, signals):
    for bad in (packed.view(np.uint64), packed[None], packed * 10, packed[:10]):
        with pytest.raises(ValueError):
            AuditSession(bad)
    bad = packed.copy()
    bad[-1] += 0.01
    with pytest.raises(ValueError):
        AuditSession(bad)
    agent = AuditSession(packed)
    for bad_time in (0, -1, 2**64, True):
        with pytest.raises(ValueError):
            observe(agent, signals[0], bad_time, last=None)
    with pytest.raises(ValueError):
        observe(agent, signals[0], 1)
    first = observe(agent, signals[0], 1, last=None)
    assert first.tick == 0 and first.local and first.version == 0
    assert agent.update() is None
    with pytest.raises(ValueError):
        observe(agent, signals[1], 2, last=None)
    with pytest.raises(ValueError):
        agent.update(replay=257)
    with pytest.raises(RuntimeError):
        observe(agent, np.full(4, np.nan), 10)
    with pytest.raises(RuntimeError):
        agent.update()


def prepare(packed, signals):
    a = AuditSession(packed, tau_ns=8_000_000)
    observe(a, signals[0], 1, last=None)
    observe(a, signals[1], 1000001)
    assert a.update() is not None
    return a


@pytest.mark.parametrize("age, expected", [(8000000, False), (8000001, True)])
def test_cut_at_seal(packed, signals, age, expected):
    agent = prepare(packed, signals)
    choice = observe(agent, signals[2], 2_000_001, lag=age - 2_000_001)
    assert choice.source_ns == 1 and choice.stamp_ns - choice.source_ns == age
    assert choice.local == expected
    assert choice.version == 1


@settings(max_examples=10, deadline=None)
@given(st.lists(st.booleans(), min_size=3, max_size=25))
def test_no_future_feedback(packed, signals, feedback):
    def run(data):
        a = AuditSession(packed)
        rows = []
        for i, ok in enumerate([None, *data]):
            result = observe(a, signals[i], i * 1000000 + 1, last=ok)
            rows.append((result.raw, a.update(replay=1, publish=i % 4 != 0)))
        return rows

    k = len(feedback) // 2
    a = run(feedback)
    b = run(feedback[:k] + [not v for v in feedback[k:]])
    assert a[: k + 1] == b[: k + 1]
