"""Counterexamples for shared signals and delayed, independent local policies."""

import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from local_selection import (
    ADAPT,
    ARMS,
    Geometry,
    Memory,
    Point,
    Proposal,
    Ticket,
    ballot,
    detect,
    settle,
    validate_signal,
    vote,
    windows,
)
from local_selection_eval import fixed_service, run

X = (1.0, 0.0, 0.0, 0.0)
Z = (0.0, 1.0, 0.0, 0.0)


def issue(j, a):
    return Ticket(j, X, Proposal(a, a, 0, a, 0))


def simple(kind, ys, q=None, signals=None):
    return run(
        kind, [X] * len(ys), ys, [True] * (len(ys) - 4) + [False] * 4 if q is None else q, [], signals
    )


def test_binary_invariance_and_reversal():
    for a, b, y in product(range(2), repeat=3):
        first = settle(issue(0, a), 4, int(a != y))
        second = settle(issue(0, b), 4, int(b != y))
        assert first.label == y == second.label
        assert (first.issued != second.issued) == ((a != y) != (b != y))
    assert settle(issue(0, 0), 4, 1).label != settle(issue(0, 1), 4, 1).label


@pytest.mark.parametrize(("t", "failure"), [(3, 0), (5, 1), (4, 2)])
def test_wrong_age_or_status(t, failure):
    with pytest.raises(ValueError, match="receipt"):
        settle(issue(0, 1), t, failure)


@pytest.mark.parametrize("arm", ARMS)
def test_no_same_tick_or_unasked_target(arm):
    horizon = 38
    q = [True] + [False] * (horizon - 1)
    first = simple(arm, [1] + [0] * (horizon - 1), q)
    assert first == simple(arm, [1] * horizon, q)
    answers = [s[0] for s in first[0]]
    assert answers[:5] == [0] * 5 and answers[5:] == [1] * (horizon - 5)
    assert first[0][4][8:10] == (2, 2)
    assert simple(arm, [0] * horizon, q)[0][4][:8] == first[0][4][:8]


def test_zero_distance_weight_and_time_order():
    g = Geometry()
    points = [Point(j, X, j % 2) for j in range(6)]
    assert g.predict(X, points) == 1
    assert g.predict(X, [Point(1, Z, 0), Point(2, X, 1)]) == 1
    assert vote([(0, points[1]), (0, points[0])]) == 0
    assert g.predict(X, []) == 0
    assert vote([(1, points[1]), (1, points[1])] + [(1.4**2, points[0])] * 3) == 0
    assert ballot(X, [Point(0, Z, 1)], True) == 0


def test_physical_ring_priority_and_newest():
    owner = Memory("H24")
    for j in range(25):
        owner.learn(j + 4, issue(j, 0), int(j in (1, 24)))
    assert owner.short[0].j == 24 and len(owner.short) == 24 and owner.answer(X).issued == 1
    subset = [Point(30, X, 1, 1), Point(12, X, 0, 0), Point(24, X, 0, 0), Point(31, Z, 0, 0)]
    assert ballot(X, subset, True) == 1 and ballot(X, subset, False) == 0


def test_replay_compares_different_sample_counts_and_prefers_long_when_tied():
    g = Geometry()
    data = [Point(j, X, int(j == 3)) for j in range(24)]
    s = detect(g, data, 27)
    assert s.scores == ((24, 1), (12, 0), (6, 0)) and s.keep == 12
    assert g.count == 276 and g.replayed == 42
    assert windows(9) == [9] and windows(10) == [10, 5] and windows(23) == [23, 11, 5]
    with pytest.raises(ValueError, match="capacity"):
        windows(25)
    tied = detect(g, [Point(j, X, 0) for j in range(24)], 27)
    assert tied.keep == 24 and not tied.triggered


def test_changed_signal_fails_closed():
    pts = [Point(j, X, 0) for j in range(10)]
    t = 13
    s = detect(Geometry(), pts, t)
    for broken in (
        s._replace(due=t + 1),
        s._replace(source=8),
        s._replace(label=1),
        s._replace(slots=s.slots[::-1]),
        s._replace(triggered=True),
        s._replace(keep=5),
        s._replace(scores=((10, 11), (5, 0))),
    ):
        with pytest.raises(ValueError):
            validate_signal(broken, pts, t)
    with pytest.raises(ValueError, match="signal injection"):
        simple("Fixed5", [0] * 14, signals=[s])


def test_same_signal_different_active_memory():
    ys = [0, 0, 0, 1] + [0] * 24 + [1] * 30 + [0] * 42
    h = simple("H24", ys)[0]
    events, cost = fixed_service(h, [X] * len(h), [])
    assert cost["distance"] > 0 and len(events) == len(ys) - 4
    activated = next(s for s in events if s.triggered)
    states = []
    for arm in ADAPT:
        fixed, delivered, first, _ = simple(arm, ys, signals=events)
        auto, own, second, _ = simple(arm, ys)
        assert fixed == auto and delivered == own == events
        assert first["replay"] == 0 and second["replay"] == cost["replay"]
        states.append(auto[activated.due + 1])
    assert states[0][6] == 1 and states[1][6] == states[2][6] == activated.keep
    assert all(s[5] == activated.keep for s in states)
    with pytest.raises(ValueError, match="first invalid receipt"):
        simple("Short", ys, signals=events[1:])
    with pytest.raises(ValueError, match="unused events"):
        simple("Dual", ys, signals=events + events[:1])


def test_receipt_dependent_detector_would_break():
    ys = [1] * 10 + [0] * 26 + [1] * 20 + [0] * 14
    h = simple("H24", ys)[0]
    ref, _ = fixed_service(h, [X] * len(h), [])
    flipped = [1 - ys[0], *ys[1:]]
    with pytest.raises(ValueError, match="first invalid receipt at t=4"):
        simple("Short", flipped, signals=ref)
    assert simple("Short", ys)[1] != simple("Short", flipped)[1]


def test_clean_radius_uses_active_class_and_exact_five_positions():
    g = Geometry()
    twins = [Point(1, X, 1)] * 6
    source = Point(3, X, 0)
    assert g.clean(twins, [source], source) == twins
    assert g.clean(twins, [Point(2, X, 0), source], source) == twins[:1]
    assert g.clean([Point(1, Z, 1)], [Point(2, X, 0), source], source) == [Point(1, Z, 1)]


def test_compression_small_classes_repeatable_and_bounded():
    bank = [Point(t, X, int(t >= 9)) for t in range(18)]
    g = Geometry()
    compact = g.fit(bank, 8)
    assert len(compact) == 8 and g.halvings == 1
    assert compact == Geometry().fit(bank, 8)
    assert [q.label for q in compact] == [0] * 4 + [1] * 4
    assert g.fit(compact, 0) == []
    assert g.halvings == 4
    assert len(Geometry().fit([Point(0, X, 0), Point(1, Z, 1)], 1)) == 0


def test_credit_uses_sealed_proposals_not_replayed_predictions():
    m = Memory("Dual")
    m.learn(4, Ticket(0, X, Proposal(1, 1, 0, 1, 0)), 1)
    assert list(m.credit) == [(0, 1, 0)]
    m.long = [Point(0, X, 1)]
    assert m.answer(X).mode == 1
    m.learn(5, Ticket(1, Z, Proposal(1, 0, 1, 1, 1)), 1)
    assert list(m.credit) == [(0, 1, 0), (1, 0, 0)] and m.answer(X).mode == 0


@pytest.mark.parametrize("kind", ADAPT)
def test_holdout_is_frozen(kind):
    stream = 48
    asked = [True] * (stream - 4) + [False] * 4
    ys = [j % 2 for j in range(stream + 6)]
    sent, signals, cost, _ = run(kind, [X] * (stream + 6), ys, asked, [])
    assert all(r == sent[stream] for r in sent[stream:])
    assert cost["peak"] == 5 and signals[-1].due == stream - 1 and len(signals) == stream - 4
