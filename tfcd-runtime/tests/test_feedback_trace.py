from __future__ import annotations

import numpy as np
import pytest

from tfcd.feedback_trace import CrossCheck, TracedSession
from tfcd.session import AuditSession


def step(trace, x, reward, tick, **kwargs):
    t = tick * 1_000_000 + 1
    return trace.step(x, reward, release_ns=t, entered_ns=t, stamp_ns=t + 10, **kwargs)


def test_failure_has_two_contexts_and_no_positive_write(packed, signals):
    trace = TracedSession("trial", packed)
    rows = [step(trace, signals[0], ok, t, replay=4) for t, ok in enumerate([None, True, True, False])]
    assert rows[0].event is None
    failure = rows[-1].event
    assert (failure.stream, failure.tick) == ("trial", 2)
    assert (failure.context_before, failure.context_after) == (0, 1)
    assert failure.outcome == "failure" and not failure.written
    assert failure.issued == rows[-2].choice.action
    assert (failure.observed_ns, failure.received_ns) == (2_000_001, 3_000_001)
    assert (trace.sources, trace.writes, trace.replays, trace.training_steps) == (3, 2, 12, 14)
    assert trace.independent_checks == 0
    assert failure.replay_steps == 4
    assert failure.published_version == 3


def test_guard_and_unpublished_are_distinct_from_loss(packed, signals):
    trace = TracedSession("filtered", packed, guarded=True)
    x = signals[0].copy()
    step(trace, x, None, 0, replay=4)
    x[:] = signals[1]
    row = step(trace, x, True, 1, replay=4, publish=False).event
    assert row.outcome == "success" and not row.written
    assert row.published_version is None and row.replay_steps == 0
    assert tuple(signals[0]) == row.reading
    assert trace.sources == 1 and trace.training_steps == 0
    row = step(trace, x, False, 2, replay=4).event
    assert row.published_version == 1 and row.outcome == "failure"
    assert trace.replays == 0


@pytest.mark.parametrize("reason", ["undelivered", "not_executed", "unobserved"])
def test_incomplete_actions_never_become_failures(packed, signals, reason):
    trace = TracedSession("end", packed)
    step(trace, signals[0], None, 0)
    with pytest.raises(ValueError):
        trace.close("failure")
    row = trace.close(reason)
    assert row.outcome == reason and row.context_after is None and row.written is None
    assert row.received_ns is None and trace.sources == trace.training_steps == 0
    with pytest.raises(RuntimeError):
        trace.close(reason)
    with pytest.raises(RuntimeError):
        step(trace, signals[1], True, 1)


def test_validation_precedes_native_consumption(packed, signals):
    with pytest.raises(ValueError):
        TracedSession("", packed)
    trace = TracedSession("bad", packed)
    for kwargs in ({"replay": 257}, {"publish": 2}, {"replay": True}):
        with pytest.raises(ValueError):
            step(trace, signals[0], None, 0, **kwargs)
    assert step(trace, signals[0], None, 0).choice.tick == 0


@pytest.mark.parametrize("guarded", [True, False])
def test_observer_preserves_raw_frames_under_replay_and_stale_publications(packed, signals, guarded):
    traced = TracedSession("same", packed, guarded=guarded)
    plain = AuditSession(packed, guarded=guarded)
    prior = reward = None
    for i, x in enumerate(signals[:180]):
        t = 1 + i * 1_000_000
        times = dict(release_ns=t, entered_ns=t, stamp_ns=t + 10)
        budget = dict(replay=i % 5, publish=i % 17 == 0)
        original = plain.observe(x, reward, **times)
        update = plain.update(**budget)
        result = traced.step(x, reward, **times, **budget)
        assert (result.choice.raw, result.update) == (original.raw, update)
        if prior:
            event = result.event
            raw = np.frombuffer(prior.raw, "<u8")
            assert (event.proposed, event.local, event.issued) == tuple(raw[9:12])
            assert event.used_local == prior.local
            assert event.context_before == prior.context
            assert event.context_after == original.context
            assert event.model_source_ns == prior.source_ns
        prior = original
        reward = bool(i % 3)
    assert traced.checkpoint() == plain.checkpoint()


def test_cross_check_is_a_separate_record_and_never_trains(packed, signals):
    with pytest.raises(ValueError):
        TracedSession("x", packed, verifier=" Feedback ")
    trace = TracedSession("x", packed, verifier="review")
    control = TracedSession("control", packed)
    report = CrossCheck("x", 0, "review", 20, False)
    for actor in (trace, control):
        step(actor, signals[0], None, 0)
    with pytest.raises(ValueError):
        step(control, signals[1], True, 1, check=report)
    for invalid in (
        CrossCheck("wrong", 0, "review", 20, False),
        CrossCheck("x", 1, "review", 20, False),
        CrossCheck("x", 0, "feedback", 20, False),
        CrossCheck("x", 0, "review", 10, False),
        CrossCheck("x", 0, "review", 1_000_002, False),
    ):
        with pytest.raises(ValueError):
            step(trace, signals[1], True, 1, check=invalid)
    assert trace.last_check_ns is None and trace.independent_checks == 0
    event = step(trace, signals[1], True, 1, replay=4, check=report).event
    step(control, signals[1], True, 1, replay=4)
    assert event.check == report and event.outcome == "success"
    assert trace.independent_checks == 1 and trace.last_check_ns == 20
    with pytest.raises(ValueError):
        step(trace, signals[2], False, 2, check=report)
    for actor in (trace, control):
        step(actor, signals[2], False, 2, replay=4)
    assert trace.independent_checks == 1 and trace.training_steps == 9
    assert trace.checkpoint() == control.checkpoint()


def test_model_source_time_is_not_publication_time(packed, signals):
    trace = TracedSession("timing", packed)
    with pytest.raises(ValueError):
        step(trace, signals[0], None, 0, publication_ns=20)
    step(trace, signals[0], None, 0)
    for kwargs in (dict(publication_ns=100), dict(publication_ns=1_000_020, publish=False)):
        with pytest.raises(ValueError):
            step(trace, signals[1], True, 1, **kwargs)
    event = step(trace, signals[1], True, 1, publication_ns=2_000_002).event
    assert event.published_ns == 2_000_002 and event.model_published_ns is None
    with pytest.raises(ValueError):
        step(trace, signals[2], True, 2)
    step(trace, signals[2], True, 3, publish=False)
    pending = trace.close()
    assert (pending.model_source_ns, pending.model_published_ns) == (1, 2_000_002)
