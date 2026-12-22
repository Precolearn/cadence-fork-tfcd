"""Test a new link decision with fresh observations, independently of its previous use."""

import itertools
import random
from dataclasses import replace

import pytest

from tfcd.door_course import LINKS, PALETTE, Room
from tfcd.door_words import ALL, Lesson, Lexicon
from tfcd.reconfirm import MODES, Bands, Evidence, Inquiry, value


def example(x, y, kind, marks, correct=True, complete=True):
    prompt = Room((0, 0, 0), (), kind, x, y)
    visible = tuple(dict.fromkeys((*marks, 4, 5)))
    return Lesson(prompt.words, visible, complete, marks, correct)


def independently(chart, rows):
    # Decode identities by enumeration. No bit masks, clause parser or update code.
    valid = []
    for permutation in itertools.permutations(range(6)):
        mapping = {PALETTE.index(word): permutation[i] for i, word in enumerate(chart.names)}
        for flip in range(4):
            errors = []
            for i, (x, y, kind, row) in enumerate(rows):
                direct = (mapping[x], mapping[y]) if kind else (mapping[x],)
                if row.complete and not set(direct) <= set(row.visible):
                    break
                reverse = kind and (flip >> chart.links.index(LINKS[kind - 1])) & 1
                actual = direct[::-1] if reverse else direct
                if (actual == row.attempted) != row.success:
                    errors.append(i)
            else:
                valid.append(not errors or errors[-1] - errors[0] + 1 == len(errors) <= 3)
                continue
            valid.append(False)
    return sum(1 << i for i, v in enumerate(valid) if v)


def test_exact_worlds_after_incomplete_sightings_and_faults():
    rng = random.Random(505)
    b = Evidence()
    log = []
    actual = (1, 3, 4, 0, 2, 5)
    for i in range(15):
        x, y = rng.sample(range(6), 2)
        kind = (1, 2, 0)[i % 3]
        target = (actual[x], actual[y]) if kind else (actual[x],)
        if kind == 2:
            target = target[::-1]
        probe = tuple(rng.sample(range(6), len(target))) if i % 3 == 0 else target
        truth = probe == target
        row = example(x, y, kind, probe, truth != (3 <= i < 6), i % 2 == 1)
        if row.complete:
            row = replace(row, visible=tuple(dict.fromkeys((*row.visible, *target))))
        log.append((x, y, kind, row))
        b = b.observe(row)
        assert b.chart.worlds == independently(b.chart, log) != 0
        assert b.chart.orientation(LINKS[0]) in (None, False)
        assert b.chart.orientation(LINKS[1]) in (None, True)
    # The random attempts on link zero have not distinguished its two directions.
    assert b.chart.orientation(LINKS[0]) is None
    missing = example(0, 1, 1, (actual[0], actual[1]))
    b = b.observe(missing)
    assert b.chart.worlds == independently(b.chart, [*log, (0, 1, 1, missing)])
    assert b.chart.orientation(LINKS[0]) is False and b.chart.orientation(LINKS[1]) is True


def test_wait_for_parseable_clause_then_adjudicate_both():
    probe = Evidence()
    first = example(0, 0, 0, (1,))
    second = example(1, 0, 0, (2,))
    seen = probe.observe(first)
    assert seen.chart.initial == first and seen.chart.worlds == ALL
    assert seen.observe(None) == seen
    next_ = seen.observe(second)
    assert next_.chart.initial is None
    assert next_.chart.worlds == independently(next_.chart, [(0, 0, 0, first), (1, 0, 0, second)])
    assert next_.chart.orientation(LINKS[0]) is None


def test_consistency_is_a_condition_not_a_command_to_continue():
    pair = example(0, 1, 1, (1, 2), True)
    e = Evidence()
    for yes in [True, False, True, False]:
        e = e.observe(replace(pair, success=yes))
    assert not e.chart.worlds
    assert not e.bands.possible and e.chart.orientation(LINKS[0]) is None
    with pytest.raises(ValueError):
        e.observe(pair)
    with pytest.raises(ValueError):
        Inquiry("first", recent=e).pick((pair.words,), LINKS[0])
    with pytest.raises(ValueError):
        Evidence(Lexicon(), Bands(one=1))
    with pytest.raises(ValueError):
        Inquiry("guess")


def test_budget_accounts_for_late_faults_and_invisible_doors():
    e = Evidence()
    hard = Evidence()
    pair = example(0, 1, 1, (1, 2))
    for turn in range(11):
        report = replace(pair, success=turn not in (4, 5, 6))
        e = e.observe(report)
        if hard.chart.worlds:
            hard = hard.observe(report, strict=True)
    assert e.bands.past and not e.bands.clean and not hard.chart.worlds
    assert e.chart.orientation(LINKS[0]) is None  # two label assignments still fit
    x = example(0, 0, 0, (1,), False, False)
    before = Evidence()
    assert before.observe(pair).observe(x).chart.worlds
    with pytest.raises(ValueError):
        before.observe(replace(pair, visible=(1,)))


def test_opposite_direction_pairs_are_separated_by_a_single_bit():
    chart = Lexicon()
    pair = example(0, 1, 1, (1, 2)).words
    v = value(chart, pair, LINKS[0])
    assert v.requested and v.understood and v.cross == v.total // 2
    chart, _ = chart.read(pair)
    positions = (0, 1, 4, 7, 10, 122, 455, 601, 1200, 1435, 2841)
    subset = replace(chart, worlds=sum(1 << p for p in positions))
    for cue in (pair, example(0, 1, 0, (0,)).words, example(2, 4, 2, (0, 2)).words):
        candidates = {}
        for i in positions:
            masks = replace(chart, worlds=1 << i).masks(cue, tuple(range(6)))
            order = next(key for key, val in masks.items() if val)
            candidates.setdefault(order, set()).add(i)
        n = max(len(group) for group in candidates.values())
        possible = [group for group in candidates.values() if len(group) == n]
        count = min(
            sum(
                ((i in group) != (j in group)) and i % 2 != j % 2
                for i, j in itertools.combinations(positions, 2)
            )
            for group in possible
        )
        v = value(subset, cue, LINKS[0])
        assert (v.cross, v.total) == (count, n * (len(positions) - n))


@pytest.mark.parametrize("method", MODES)
def test_selection_uses_only_visible_tokens(method):
    prompts = (example(1, 0, 0, (0,)).words, example(1, 0, 1, (0, 1)).words)
    test = Inquiry(method)
    assert test.pick(prompts, LINKS[0]) == (0 if method == "first" else 1)
    assert test.observe(None) == test and test.available == ALL
    with pytest.raises(ValueError):
        test.pick((), LINKS[0])
    with pytest.raises(ValueError):
        test.pick(prompts * 9, LINKS[0])
