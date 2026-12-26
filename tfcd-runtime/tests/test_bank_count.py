"""Verify fresh-order claims, one-ring clipping and read-only bank telemetry."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bank_count_build as build
import bank_count_scores as study
import check_bank_count as audit


@pytest.mark.parametrize("key", ["A3x64", "A2x96", "F1x64", "L2x96", "F3x96"])
def test_sealed_sizes_match_observer_without_perturbing_actions(tmp_path, key):
    models, points, labels = study.fixture()
    x, y = points[0], labels[0]
    h, score = audit.comparators(x, y)
    nearest = audit.nearest(x, y, 48)
    assert (y[60:] == nearest).sum() == score
    ref = audit.native(audit.reference(tmp_path, key))
    observer = tmp_path / "observer"
    observer.mkdir()
    lib = build.instrument(observer, key)
    assert lib.tfcd_bank_level(None) == 2**32 - 1
    a, b = hashlib.sha256(), hashlib.sha256()
    actual = study.replay(lib, key, models[0], x, y, h, np.r_[np.zeros(60, int), nearest], a)
    expected = audit.history(ref, key, models[0], x, y, h, nearest, b)
    assert a.digest() == b.digest() and actual == expected
    correct, changes, writes, available, partial, own, other = actual
    assert correct - score == own - other and available <= 620 * audit.parameters(key)[1]
    if key.startswith("F"):
        assert writes == 680
    if key == "F1x64":
        assert (changes, partial, available) == (0, 4, 620 * 64 - 10)


@pytest.mark.parametrize("width", [48, 64, 96, 192])
def test_recent_ties_no_future_and_empty_slots(width):
    x = np.zeros((680, 4))
    y = np.arange(680) % 2
    assert np.array_equal(audit.nearest(x, y, width), 1 - y[60:])
    y[60:] = 1
    assert audit.nearest(x, y, width)[0]


@pytest.mark.parametrize(
    "values,passes",
    [
        ([0] * 8, False),
        ([-2] * 8, False),
        ([1] * 8, True),
        ([0] * 7 + [90], False),
        ([1] * 7 + [-1], True),
        ([1] * 7 + [-2], False),
    ],
)
def test_exact_interval_requires_positive_mean_and_room_for_spread(values, passes):
    rows, total, spread, worst, leave, ok = study.lower(values)
    assert rows == values and total == sum(values) and worst == min(values)
    assert leave == sum(sorted(values)[:-1]) and ok is passes
    assert spread == sum((a - b) ** 2 for i, a in enumerate(values) for b in values[i + 1 :])


def test_one_failed_seed_cannot_hide_in_a_pooled_average():
    cells = {
        str(j): {
            w: dict(
                base={k: 4 for k in study.BASIC},
                arm={m: [6 if m == "A2x96" else 5] for m in build.LAYOUTS},
            )
            for w in ("fixed", "reversing")
        }
        for j in (*study.OLD, *study.FRESH)
    }

    def decision():
        report = study.summarize(cells)
        assert report == audit.gates(cells)
        return report

    assert decision()["primary"] and decision()["attribution"]
    cell = cells[str(study.OLD[-2])]["fixed"]["arm"]["A2x96"]
    cell[0] = 3
    assert not decision()["primary"] and decision()["attribution"]
    cell[0] = 4
    assert decision()["primary"]
    cells[str(study.FRESH[0])]["reversing"]["arm"]["A1x96"][0] = 70
    assert decision()["primary"] and not decision()["attribution"]
    cells[str(study.FRESH[-1])]["reversing"]["arm"]["A2x96"][0] = 3
    assert decision()["counts"]["reversing"]["A2x96"] == [8, 63]


def test_invalid_config_and_wrong_number_of_rounds():
    with pytest.raises(RuntimeError, match="configuration"):
        build.layout("A2x192")
    with pytest.raises(ValueError, match="arm"):
        audit.parameters("A2x192")
    with pytest.raises(RuntimeError, match="rounds"):
        study.lower([150] * 7)
