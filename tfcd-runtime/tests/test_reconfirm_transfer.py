"""Separate direction, position, event time and unavailable pair checks."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import reconfirm_transfer as t

from tfcd.intervals import Event
from tfcd.memory_scene import Transition


def test_boards_do_not_span_sources_or_include_short_tails():
    assert t.pick([list(range(7)), list(range(9)), list(range(3))]) == [(1, 0, list(range(8)))]
    assert t.arrangement(0, 0) != t.arrangement(1, 0) != t.arrangement(1, 1)


@pytest.mark.parametrize("answer", t.ANSWERS)
def test_direction_is_local_and_unknown_never_reads_times(answer):
    rows = [Transition(Event(1 + 3 * i, 0, False), Event(3 + 3 * i, 1, False)) for i in range(8)]
    real = [1, 4, None, 11, 11] + [None] * 33
    for found in [real, [4, 1, 14, None, 11] + [None] * 33]:
        model = t.Direction(t.d.LINKS[0], answer)
        assert model.orientation(t.d.LINKS[1]) is None
        scores = t.paired(rows, real, found, t.d.LINKS[0], answer)["counts"]
        for truth, c in enumerate(scores):
            assert c == t.counts_for(real, found, answer, bool(truth))
            assert c["n"] == 703 and c["eligible"] == 5
            if answer is None:
                assert c["reads"] == c["spurious"] == 0 and c["retained"] == 5
            elif real == found:
                assert c["correct" if truth == answer else "wrong"] == 5 and c["reads"] == 10
            else:
                assert c["spurious"] > 0 and c["retained"] > 0


def test_known_direction_cannot_access_inconsistent_times():
    events = [Transition(Event(1, 0, False), Event(4, 1, False)) for i in range(8)]
    real = [1, 4] + [None] * 36
    with pytest.raises(ValueError, match="unexpected time"):
        t.paired(events, real, real, t.d.LINKS[0], True)
    assert not t.paired(events, real, real, t.d.LINKS[0], None)["counts"][0]["reads"]
