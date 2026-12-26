"""Distinguish a changed stored vote from a separate confidence intervention."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_vote_state as audit
import vote_state_scores as score
from check_margin_witness import GATE


def state(i, j, y):
    return dict(after_commit={"checkpoint": i}, after_feedback={"checkpoint": j}, issued=y)


@pytest.mark.parametrize("i", range(3))
@pytest.mark.parametrize("field", ["after_commit", "after_feedback", "issued"])
def test_every_coordinate_matters(i, field):
    a = state(0, 2, 0)
    b = state(1, 3, 1)
    p = [a, b, a, b]
    assert score.distinguish(p) == [True, True, False, True]
    p[i] = p[i] | {field: 2 if field == "issued" else {"checkpoint": 12}}
    assert not score.distinguish(p)[1]


def test_confidence_case_and_interaction():
    a, b = state("a", "A", 0), state("b", "B", 1)
    assert score.distinguish([a, a, b, b]) == [True, False, True, True]
    assert score.distinguish([a, b, b, b]) == [True, False, False, True]


@pytest.mark.parametrize("bad", ["pre", "confidence", "checkpoint", "decision"])
def test_auditor_cannot_substitute_endpoints_without_evidence(bad):
    a = state(0, 2, 0)
    b = state(0 if bad == "checkpoint" else 1, 3, int(bad != "decision"))
    with pytest.raises(ValueError):
        audit.expand((0, False, a), (int(bad == "pre"), bad == "confidence", b))


@pytest.mark.parametrize("u", [False, True])
def test_common_unsure_projects_both_rows(u):
    a, b = state(0, 2, 0), state(1, 3, 1)
    assert audit.expand((0, u, a), (0, u, b)) == (0, [u, u], [a, b, a, b])


@pytest.mark.parametrize(
    "x,expected",
    [
        (-0.3, [False, False, False]),
        (0.2, [False, False, False]),
        (np.nextafter(0.2, 1), [True, False, False]),
        (0.7114450898773808, [True, False, False]),
        (np.nextafter(0.7114450898773808, 1), [True, False, True]),
        (1, [True, False, True]),
        (np.nextafter(1.0, 2.0), [True, True, True]),
    ],
)
def test_firing_boundaries(x, expected):
    assert score.truth_flags(x, 0.03, 1.01) == expected


@pytest.mark.parametrize("fast", [0.0, 1.0, np.nextafter(1.01, 0), 1.01, 1.02])
def test_separate_impulse_from_search(fast):
    assert score.truth_flags(0.91, 0.03, fast) == [True, False, fast >= 1.01]
    assert score.truth_flags(0.91, np.nextafter(0.03, 0), fast) == [True] * 3


def test_same_choice_can_trigger_search_after_success():
    mixed = np.array([-1.9, 0.01])
    ring = np.array([-1.9, -0.95])
    assert mixed.argmax() == ring.argmax() == 1 and max(mixed.max(), ring.max()) <= 0.2
    assert not score.truth_flags(-float(mixed[1]), 0.19, 1.11)[2]
    assert score.truth_flags(-float(ring[1]), 0.19, 1.11) == [True, False, True]


def test_snapshot_coordinates_are_distinct():
    raw = np.zeros(GATE + 28, dtype="<u8")
    raw[5:8] = [1, 2, 1]
    raw[525:527] = [9, 11]
    raw[GATE : GATE + 4] = [1, 2, 16, 0]
    raw.view("<f8")[GATE + 4 : GATE + 6] = [0.75, 0.125]
    raw.view("<f8")[GATE + 26 : GATE + 28] = [-1.25, -0.75]
    item = score.state(bytes(64) + raw.tobytes())
    assert item["positives"] == [9, 11]
    assert item["gate"] == [1, 2, 16, 0]
    assert item["votes"] == [-1.25, -0.75]
    assert item["filters"] == [0.75, 0.125]
    assert item["context"] == 1 and item["regions"] == 2
