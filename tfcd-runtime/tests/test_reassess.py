"""Changing order must retain jointly consistent trajectories, including missed trials."""

import itertools
import random
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_reassess import boundaries, histories, verify_trace

from tfcd.door_course import LINKS, PALETTE, Room
from tfcd.door_words import ALL, Lesson, Lexicon
from tfcd.reassess import (
    LIMIT,
    METHODS,
    History,
    Report,
    Review,
    Tracker,
    Windows,
    ambiguity,
    open_directions,
)


def cue(a, b, kind=1):
    return Room((0, 0, 0), (), kind, a, b).words


def real_masks(chart, log, cutoff=8):
    """Explicitly enumerate color assignments and sets of closing link directions."""
    result = 0
    for order, perm in enumerate(itertools.permutations(range(6))):
        mapping = {PALETTE.index(word): perm[i] for i, word in enumerate(chart.names)}
        actual = []
        for item in log:
            if item is None:
                actual.append(())
                continue
            x, y, k, row = item
            direct = (mapping[x], mapping[y]) if k else (mapping[x],)
            if row.complete and not set(direct) <= set(row.visible):
                break
            slot = chart.links.index(LINKS[k - 1]) if k else -1
            actual.append((slot, direct, row.attempted, row.success))
        else:

            def possible(before, after, change, actual=actual):
                wrong = []
                for i, rec in enumerate(actual):
                    if not rec:
                        continue
                    slot, direct, plan, got = rec
                    mask = before if i < change else after
                    target = direct[::-1] if slot >= 0 and mask & (1 << slot) else direct
                    if (target == plan) != got:
                        wrong.append(i)
                return not any(a + 3 <= b and b + 3 <= c for a, b, c in itertools.combinations(wrong, 3))

            for current in range(4):
                if any(
                    possible(old, current, n)
                    for n in range(min(cutoff, len(log)) + 1)
                    for old in range(4)
                ):
                    result |= 1 << (order * 4 + current)
    return result


def test_marker_and_link_correlations_match_scalar_trajectories():
    rng = random.Random(1289)
    actual = (1, 5, 2, 3, 4, 0)
    actor = Review("turn")
    trace = []
    for i in range(20):
        if i in (3, 9):
            trace.append(None)
            actor = actor.observe(None)
            continue
        a, b = rng.sample(range(6), 2)
        kind = (1, 2, 0)[i % 3]
        direct = (actual[a], actual[b]) if kind else (actual[a],)
        target = direct[::-1] if kind == 2 or (kind == 1 and i >= 5) else direct
        chosen = tuple(rng.sample(range(6), len(target))) if i % 4 == 0 else target
        complete = i % 3 != 2
        visible = tuple(dict.fromkeys((*chosen, *(target if complete else ()), 4)))
        reported = (chosen == target) ^ (i in (0, 2, 10, 11, 12))
        lesson = Lesson(cue(a, b, kind), visible, complete, chosen, reported)
        actor = actor.observe(lesson)
        trace.append((a, b, kind, lesson))
        assert actor.orientation(LINKS[0]) in (None, True)
        assert actor.orientation(LINKS[1]) in (None, True)
        if i in (4, 7, 11, 19):
            assert actor.available == real_masks(actor.plan, trace) != 0
            for link in LINKS:
                verify_trace(actor.track, link)


def test_pre_clauses_and_silent_rounds_count_when_a_contrast_arrives():
    controller = Review("turn")
    first = Lesson(cue(0, 1, 0), (0, 2), True, (0,), True)
    pair = Lesson(cue(1, 0), (1, 0), True, (1, 0), True)
    entries = [first, None, first, first, first, None, first, first]
    for inc in entries:
        controller = controller.observe(inc)
        assert controller.plan.worlds == ALL
    assert controller.track.pending == tuple(entries)
    controller = controller.observe(pair)
    assert controller.track.chart.initial is None
    assert len(controller.track.reports) == 9
    log = [(0, 1, 0, inc) if inc else None for inc in entries] + [(1, 0, 1, pair)]
    assert controller.available == real_masks(controller.plan, log)
    assert verify_trace(controller.track, LINKS[0]) is None


def test_change_points_do_not_repair_an_impossible_marker():
    assert open_directions(1 << 19) == 15 << 16
    assert open_directions(0) == 0 and open_directions(ALL) == ALL
    rec = History().append(Report(1, 1), may_change=True)
    assert rec.possible == 15
    rec = rec.append(Report(0, ALL), may_change=True)
    assert not rec.possible


def test_holes_can_still_be_covered_but_a_third_distant_error_cannot():
    t = Windows(1)
    for i in range(11):
        t = t.step(Report(1, int(i not in (0, 2, 5, 6, 7, 10))))
        assert bool(t.possible) == (i < 10)
    assert histories(10)["binary"] == 1024


def test_minimum_stability_need_is_inferred_instead_of_looking_up_a_switch():
    # In this tiny model only the first color permutation is possible.
    # Direct observation of the link on each trial rules out the other direction after seven.
    seq = (Report(15, 5),) * 15
    record = Tracker(chart=Lexicon(links=LINKS, worlds=5), reports=seq)
    assert record.dwell(LINKS[0]) == 7 and record.dwell(LINKS[1]) is None
    sets = list(boundaries(seq))
    assert sets[8] == 5 and sets[9] == 15 and sets[-1] == 15
    # Insufficient informative trials. Two bounded windows can cover all of them.
    assert replace(record, reports=seq[:6]).dwell(LINKS[0]) is None


@pytest.mark.parametrize("mode", METHODS)
def test_admission_limits_and_missing_reports(mode):
    a = Review(mode)
    for _ in range(LIMIT):
        assert a.orientation(LINKS[0]) is None
        assert a.pick((cue(0, 1),), LINKS[0]) == 0
        a = a.observe(None)
    with pytest.raises(ValueError):
        a.pick((cue(0, 1),), LINKS[0])
    with pytest.raises(ValueError):
        a.observe(None)
    with pytest.raises(ValueError):
        Review("bad")
    with pytest.raises(ValueError):
        Review(mode).pick((), LINKS[0])


def test_early_room_choice_uses_sight_not_unseen_solutions():
    pair = cue(2, 3)
    first = cue(0, 1, 0)
    assert ambiguity(Lexicon(), pair, LINKS[0]) < ambiguity(Lexicon(), first, LINKS[0])
    assert Review("separate").pick((first, pair), LINKS[0]) == 1
    # At the switch boundary only the fresh-start control discards colors.
    learned = Lesson(pair, (1, 2, 3, 4), True, (1, 2), True)
    for mode in ("turn", "separate", "visible", "restart"):
        live = Review(mode)
        for _ in range(8):
            live = live.observe(learned)
        assert (live.plan.worlds == ALL) == (mode == "restart")
        assert live.orientation(LINKS[0]) is None


def test_reliable_presence_overrides_every_temporal_trajectory():
    case = Lesson(cue(2, 3), (1, 2), True, (1, 2), True)
    live = Review("turn").observe(case).observe(replace(case, visible=(3, 4), attempted=(3, 4)))
    assert not live.available and live.orientation(LINKS[0]) is None
    with pytest.raises(ValueError):
        live.observe(None)


def test_forced_prior_change_can_make_zero_stable_rounds_sufficient():
    # One change can explain seven observations in each direction. Two
    # three-round windows cannot fake seven discrepancies in either half.
    reports = (Report(15, 5),) * 7 + (Report(15, 10),) * 7
    tracker = History()
    for i, row in enumerate(reports):
        tracker = tracker.append(row, may_change=i < 8)
    record = Tracker(chart=Lexicon(links=LINKS, worlds=10), state=tracker, reports=reports)
    choices = list(boundaries(reports))
    assert choices[0] == 0 and choices[8] == choices[-1] == 10
    assert open_directions(choices[8]) == 15
    assert record.dwell(LINKS[0]) == 0
    assert verify_trace(record, LINKS[0]) == 0
