"""Attack clipping at surviving islands, joint event times and unsafe early exits."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import math
import struct
from collections import defaultdict

import check_cut_elimination as audit
import cut_elimination_eval as e
from check_cut_replay import intersections

NAME = "250/vote_low"


def event(lo, hi, bits=0, n=1, writes=1):
    return (
        bytes([250, 1])
        + bits.to_bytes(85, "little")
        + bytes([2])
        + struct.pack("<ddII", lo, hi, n, writes)
    )


def domain(*spans):
    return {k: list(spans) if k == NAME else [] for k in e.KEYS.values()}


def fire():
    return defaultdict(lambda: [0] * 4)


@pytest.mark.parametrize("position", [-0.125, 0.0, 0.5, math.ldexp(1.0, -90)])
def test_clip_and_score_equal_events(position):
    raw = event(-32, position, 1 << 60) + event(position, 32, 1 << 59)
    live = domain([-1, 1])
    rec = e.read_trial(raw, live, np.zeros(680, dtype=int))
    events = fire()
    for world in range(2):
        assert audit.allocate(raw, [(NAME, -1, 1)], 0, world, [events], [("tie", NAME, position)]) == {
            "tie": 620
        }
    expected, cols = audit.sweep((NAME, -1, 1), events, [620, 620], people=1)
    output, rows = e.narrow(live, [rec] * 40, [620 * 20, 620 * 20])
    assert cols == [(-1, position, [-1, -1]), (position, 1, [0, 0])]
    assert output == domain([position, 1]) and rows[0]["best_floor"] == expected["best_floor"] == 0
    assert rows[0]["segments"] == expected["segments"] == 2
    trials = list(intersections(raw, rows))
    assert [t for _, t in trials] == [math.nextafter(position, -math.inf), math.nextafter(1, -math.inf)]


@pytest.mark.parametrize(
    "bad", [-0.1, 0.1, math.nextafter(0, 1), math.nextafter(0, -1), -math.inf, math.nan]
)
def test_holes_overlaps_never_repaired(bad):
    raw = event(-32, 0) + event(bad, 32)
    with pytest.raises(RuntimeError, match="chain"):
        e.read_trial(raw, domain([-1, 1]), np.zeros(680))
    with pytest.raises(ValueError, match="coverage"):
        audit.allocate(raw, [(NAME, -1, 1)], 0, 0, [fire()])
    with pytest.raises(ValueError, match="nonoverlap"):
        list(intersections(raw, [{"name": NAME, "span": [-1, 1]}]))


@pytest.mark.parametrize("n,writes", [(0, 0), (0, 1), (3, 4)])
def test_event_counter(n, writes):
    raw = event(-32, 32, n=n, writes=writes)
    with pytest.raises(RuntimeError, match="events"):
        e.read_trial(raw, domain([-1, 1]), np.zeros(680))
    with pytest.raises(ValueError, match="branch"):
        audit.allocate(raw, [(NAME, -1, 1)], 0, 0, [fire()])


@pytest.mark.parametrize("batch", [0, 2, 39, 41])
def test_no_partial_batch(batch):
    with pytest.raises(RuntimeError, match="full batch"):
        e.narrow(domain([-1, 1]), [[(np.array([-1.0]), np.array([620]))]] * batch, [1, 1])


def test_surviving_gap_cannot_be_filled():
    raw = event(-32, 32) * 2
    live = domain([-3, -1], [1, 2])
    rec = e.read_trial(raw, live, np.zeros(680))
    keep, rows = e.narrow(live, [rec] * 40, [12400, 12400])
    assert keep == live and len(rows) == 2
    with pytest.raises(ValueError, match="coverage end"):
        audit.allocate(
            raw, [(NAME, -3, -1), (NAME, 1, 2)], 0, 0, [fire(), fire()], [("excluded", NAME, 0)]
        )


@pytest.mark.parametrize("fixed,reverse", [(619, 620), (620, 619), (620, 620), (618, 620)])
def test_reverse_cannot_pay_fixed(fixed, reverse):
    live = domain([-1, 1])
    raw = [[(np.array([-1.0]), np.array([q]))] for q in (fixed, reverse)] * 20
    _, regions = e.narrow(live, raw, [620 * 20, 619 * 20])
    assert bool(regions[0]["kept"]) == (fixed >= 620 and reverse >= 619)
    assert regions[0]["worst"] == [(fixed - 620) * 20, (reverse - 619) * 20]


@pytest.mark.parametrize("person", range(4))
def test_one_bad_person_does_not_veto(person):
    raw = [[(np.array([0.0]), np.array([600 if i != person else 580]))] for i in range(40)]
    out, rows = e.narrow(domain([0, 1]), raw, [11980, 11980])
    assert rows[0]["kept"] == [[0, 1]] and out == domain([0, 1])


def test_no_duplicate_anchor():
    assert len(e.ORDER) == len(set(e.ORDER)) == 199 and 2027072101 not in e.ORDER
    assert list(e.ORDER) == audit.SEEDS
