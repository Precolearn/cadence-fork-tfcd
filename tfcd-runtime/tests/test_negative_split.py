"""Catch false islands, missing sentinels and unmeasured threshold claims."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import json
import math
import struct
from collections import defaultdict

import check_negative_split as audit
import negative_split_scores as s
from check_negative_split_replay import last


def paths(regions, k=0):
    return [bytes([250, k, 2]) + struct.pack("<ddII", a, b, n, m) for a, b, n, m in regions]


def check_split(rows, k=0):
    s.check_partition(
        np.array([r[:2] for r in rows]), np.array([r[2:] for r in rows]), np.full(len(rows), 2), k
    )


@pytest.mark.parametrize("z", [0.0, -0.0, 0.5, 1.0, -0.375])
@pytest.mark.parametrize("direction", [-math.inf, math.inf])
def test_one_ulp_hole_or_overlap_is_never_rounded(z, direction):
    parts = [(-32, z, 3, 3), (math.nextafter(z, direction), 32, 3, 0)]
    with pytest.raises(RuntimeError, match="coverage"):
        check_split(parts)
    with pytest.raises(ValueError, match="broken chain"):
        list(audit.partition(paths(parts), [(250, 0)]))


@pytest.mark.parametrize("a,b", [(0, 0), (-33, 0), (-1, 33), (1, 0), (math.nan, 0), (0, math.inf)])
def test_unreplayable_interval(a, b):
    with pytest.raises(ValueError, match="finite endpoints"):
        last(a, b)


@pytest.mark.parametrize("k", range(7))
def test_both_extreme_decisions(k):
    rows = [(-32, 0, 3, 3 * (1 - k % 2)), (0, 32, 2, 2 * (k % 2))]
    if k == 6:
        with pytest.raises(RuntimeError, match="parameter-free"):
            check_split(rows, k)
        with pytest.raises(ValueError, match="no-cut"):
            list(audit.partition(paths(rows, k), [(250, k)]))
        rows = [(-32, 32, 4, 1)]
    check_split(rows, k)
    assert len(list(audit.partition(paths(rows, k), [(250, k)]))) == 1
    if k < 6:
        rows[0] = (-32, 0, 3, 2)
        with pytest.raises(RuntimeError, match="sentinels"):
            check_split(rows, k)
        with pytest.raises(ValueError, match="terminal"):
            list(audit.partition(paths(rows, k), [(250, k)]))


def synthetic(bounds, values, clean=680, fault=680):
    changes = defaultdict(lambda: [0] * 4)
    audit.change(changes, 0, -32, 32, clean)
    audit.change(changes, 1, -32, 32, fault)
    for (a, b), v in zip(bounds, values, strict=True):
        audit.change(changes, 2, a, b, v)
    first = audit.combine(changes, 680, [[0], [0]], False)

    def tape(spans, points):
        n = len(points)
        return (
            np.asarray(spans, float),
            np.asarray(points),
            np.zeros((n, 596), "u1"),
            np.zeros((n, 2), int),
            np.zeros((n, 12), int),
        )

    group = [tape([(-32, 32)], [val]) for val in (clean, fault)]
    group += [tape(bounds, values)] + [tape([(-32, 32)], [0])] * 39
    other = s.analyze(group, [[0], [0]], 680, 0)
    del other["retained"]
    assert other == first
    return first


def test_one_representable_point_with_odd_mantissa():
    a = math.nextafter(1.0, 2.0)
    b = math.nextafter(a, 2.0)
    assert (a + b) / 2 == b
    r = synthetic([(-32, a), (a, b), (b, 32)], [-1, 0, -1])
    assert r["passed"] == [[a, b]] and r["midpoint"] == last(a, b) == a
    assert r["at_choice"] == [0, 0]


def test_equal_width_uses_left_and_zero_is_feasible():
    r = synthetic([(-32, 1), (1, 2), (2, 6), (6, 7), (7, 32)], [-1, 0, -1, 20, -1])
    assert r["passed"] == [[1, 2], [6, 7]] and r["midpoint"] == 1.5
    assert r["at_choice"] == [0, 0]


def test_compensating_events_at_signed_zero_never_create_a_point():
    events = defaultdict(lambda: [0] * 4)
    for j in (0, 1):
        audit.change(events, j, -32, 32, 680)
    audit.change(events, 2, -32, -0.0, 3)
    audit.change(events, 2, -0.0, 32, 8)
    audit.change(events, 2, -32, 0.0, 5)
    audit.change(events, 2, 0.0, 32, 0)
    result = audit.combine(events, 680, [[9], [0]], False)
    assert result["passed"] == [] and result["best_floor"] == -1 and result["segments"] == 2
    events[32][2] += 1
    with pytest.raises(ValueError, match="unclosed"):
        audit.combine(events, 680, [[9], [0]], False)


@pytest.mark.parametrize("a,b", [(679, 679), (680, 679), (-1, 680), (680, -1)])
def test_one_bad_path_excludes_any_immediate_lead(a, b):
    r = synthetic([(-32, 32)], [100], a, b)
    assert r["immediate"] == [[-32, 32]] and not r["delayed"] and r["best_floor"] is None


def test_recorded_coverage_and_frozen_choices():
    data = json.loads((s.TABLE.parent / "negative-split.json").read_bytes())
    assert sum(data["meta"]["counts"]) == 36407 and sum(data["meta"]["counts"][:2]) == 112
    rows = data["panels"]
    assert len(rows) == 14 and sum(p["segments"] for p in rows.values()) == 32211
    for key, row in rows.items():
        assert row["midpoint"] == (None if key.endswith("/local_against") else s.midpoint(row["passed"]))
    assert rows["250/local_against"]["at_choice"] == [167, 16]
    assert rows["254/local_against"]["at_choice"] == [177, -38]
    assert [len(rows[f"{t}/{k}"]["passed"]) for t in (250, 254) for k in audit.NAMES[:6]] == [
        0,
        14,
        6,
        0,
        0,
        11,
        0,
        11,
        12,
        0,
        0,
        9,
    ]
