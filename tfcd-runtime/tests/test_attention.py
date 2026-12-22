"""The learner may postpone a question but never borrow one or use a future example."""

import random

import pytest

from tfcd.attention import MODES, Allowance, Index, Survey, average, strength
from tfcd.grove import CAP, PER_WORD
from tfcd.scout import coordinates, separation


def row(i):
    return (i, i + 2, i + 1, i, i, i, i, -i, i, 0) * 3


def test_match_references_and_alternative_against_scalar():
    rng = random.Random(448)
    hay = tuple((f"w{i % 7}", row(rng.randrange(1000))) for i in range(67))
    index = Index(hay)
    for x in range(0, 1500, 3):
        v = row(x)
        match = index.match(v)
        ranked = sorted(
            (separation(coordinates(v), coordinates(t)), i, w) for i, (w, t) in enumerate(hay)
        )
        d, j, w = ranked[0]
        r, k, b = next(line for line in ranked if line[2] != w)
        assert match == (w if d < r else None, d, j, b, r, k)
        assert match.accepted == (w if d < 100 and d * 5 < 4 * r else None)
    assert Index(()).match(row(1)).guess is None
    duplicate = Index((("東", row(14)), ("南", row(14))))
    assert duplicate.match(row(14)).guess is None
    simple = Index((("南", row(14)),))
    assert simple.match(row(14)).accepted is None


def test_prune_an_old_near_duplicate_protects_other_words():
    samples = (("乙", row(32)), *(("甲", row(i * 256)) for i in range(PER_WORD)))
    initial = Index(samples)
    target = row(1024)
    assert initial.retire("甲", target) == 5
    first = initial.taught("甲", target, fifo=True)
    later = initial.taught("甲", target)
    assert later.lessons == samples[:5] + samples[6:] + (("甲", target),)
    assert first.lessons[1] == samples[2]
    assert first.lessons[0] == later.lessons[0] == samples[0]
    assert initial.lessons == samples
    full = Index(tuple((f"w{i}", row(i)) for i in range(CAP)))
    with pytest.raises(ValueError):
        full.taught("額外", target)
    assert full.taught("w3", target).lessons[-1][1] == target


def test_credit_delay_skipping_and_no_backfill():
    view = Survey(Index((("熟悉", row(0)),)))
    positions = []
    for s in range(1, 401):
        event = view.observe(row(0))
        if event.request and event.request.ask:
            positions.append(s)
            view.teach(None)
            with pytest.raises(ValueError):
                view.teach("late")
    assert positions[0] > 60 and positions[0] <= 240
    assert view.balance.spent == len(positions)
    assert view.memory.lessons == (("熟悉", row(0)),)
    assert view.balance.history[-1] == row(0)


@pytest.mark.parametrize("mode", MODES)
def test_every_prefix_affordable_even_with_delays(mode):
    session = Survey(Index(()), mode=mode)
    questions = 0
    for i in range(1000):
        event = session.observe(row((i * 7) % 800), slot=11)
        if event.request and event.request.ask:
            questions += 1
            assert session.pending == event.context and (i + 1) % 5 == 0
            session.teach("示範")
        assert questions <= (i + 1) // 60 and questions == session.balance.spent
    assert len(session.balance.history) == min(questions, 12)
    if mode == "minute":
        assert questions == 16
    elif mode == "observe":
        assert questions == 0
    else:
        assert questions >= 12


def test_interruption_and_delayed_label_are_explicit():
    session = Survey(Index(()), mode="minute")
    for i in range(60):
        event = session.observe(row(i))
    assert event.match.guess is None and event.request.ask
    first = event.context
    for _ in range(7):
        event = session.observe(row(900))
    session.teach("先前")
    assert session.memory.lessons == (("先前", first),) and event.context != first
    for _ in range(53):
        session.observe(row(33))
    assert session.pending
    session.interrupt()
    with pytest.raises(ValueError):
        session.teach("舊問題")
    assert session.observe(row(0)).context == row(0)


def test_resume_at_spending_boundary_preserves_the_next_question():
    agent = Survey(Index((("甲", row(3)), ("乙", row(70)))))
    for j in range(90):
        out = agent.observe(row(j))
        if out.request and out.request.ask:
            agent.teach("丙")
    restored = Survey(agent.memory, balance=agent.balance, recent=agent.recent)
    for j in range(90, 301):
        event = agent.observe(row(j))
        assert restored.observe(row(j)) == event
        if event.request and event.request.ask:
            restored.teach("丁")
            agent.teach("丁")
    assert restored.memory.lessons == agent.memory.lessons


def test_signed_floor_and_bad_history():
    assert average((row(0), row(1)))[7] == -1
    assert strength(row(10)) >= strength(row(0))
    for history in ((), (row(0),) * 6):
        with pytest.raises(ValueError):
            average(history)
    for args in ((60, 2, ()), (30, 1, (row(1),)), (59, 0, ()), (0, True, ()), (60, 1, ())):
        with pytest.raises(ValueError):
            Allowance(*args)
    with pytest.raises(ValueError):
        Survey(Index(())).observe(row(1), slot=12)
