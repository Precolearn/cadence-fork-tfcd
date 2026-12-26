"""Negative controls for closed binary64 regions and delayed state comparisons."""

import json
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_margin_witness as audit
import margin_witness_eval as raw
import margin_witness_scores as report
from check_impulse_limit import unpack

EVIDENCE = json.loads((audit.ROOT / "research/evidence/margin-witness.json").read_bytes())


def region(box):
    return tuple(raw.value(k) for k in box)


def test_one_pass_discriminator():
    m, f = 0.6, 1.05
    v = np.array(
        [
            [0.03, f, m],
            [0.03, f, math.nextafter(m, 1)],
            [0.03, math.nextafter(f, 1), 0.9],
            [math.nextafter(0.03, 0), 1.045, 0.5],
            [0.1, 1.1, -2.5],
        ]
    )
    b = raw.rectangle(v, raw.index(m), raw.index(f))
    assert region(b) == (m, m, f, f)
    z = list(audit.FRAME)
    for s, a, x in v:
        audit.constrain(z, m, f, s, a, x)
    assert tuple(z) == region(b)


@pytest.mark.parametrize("slot", range(3))
@pytest.mark.parametrize("number", [math.nan, math.inf, -math.inf])
def test_non_finite_state(slot, number):
    v = np.array([[0.03, 1.03, 0.9]])
    v[0, slot] = number
    with pytest.raises(RuntimeError, match="finite"):
        raw.rectangle(v, raw.BOX[0], raw.BOX[2])
    with pytest.raises(ValueError, match="finite"):
        audit.constrain(list(audit.FRAME), 0.2, 1.01, *v[0])


@pytest.mark.parametrize(
    "code",
    [
        "7ff0000000000000",
        "7ff8a11111111111",
        "-000000000000001",
        "8000000000000000",
        "0000",
        "3FF0000000000000",
        1,
    ],
)
def test_malformed_rank(code):
    with pytest.raises(ValueError):
        audit.number(code)


@pytest.mark.parametrize("dm,df", list(product(range(3), repeat=2)))
def test_singleton_missing_even_when_axis_projections_cover(dm, df):
    x, y = raw.index(0.35), raw.index(1.06)
    whole = (x, x + 2, y, y + 2)
    hole = x + dm, x + dm, y + df, y + df
    strips = raw.subtract(whole, hole)
    points = {(a, b) for a in range(x, x + 3) for b in range(y, y + 3)}
    assert all(
        sum(raw.contains(z, a, b) for z in strips) == int((a, b) != (hole[0], hole[2])) for a, b in points
    )
    with pytest.raises(ValueError):
        audit.cover(list(map(region, strips)), region(whole))
    audit.cover(list(map(region, [*strips, hole, hole])), region(whole))


def test_complete_partition_including_zero_and_nonmonotone_islands():
    x, y = raw.index(0.2), raw.index(1.01)
    d = x, x + 4, y, y + 4
    rng = np.random.default_rng(486624)
    for _ in range(30):
        groups = []
        exact = np.zeros((5, 5), dtype=int)
        for _i in range(20):
            group = {}
            for a, b in [(0, 1), (2, 4)]:
                mid = int(rng.integers(4))
                for c, e in ((0, mid), (mid + 1, 4)):
                    w = int(rng.integers(-1, 2))
                    group[x + a, x + b, y + c, y + e] = (w, "test")
                    exact[a : b + 1, c : e + 1] += w
            groups.append(group)
        tiles, stats = report.sieve(groups, d)
        alt = [[(*region(z), v[0]) for z, v in group.items()] for group in groups]
        dims, low, high, count, checked = audit.sweep(alt, region(d))
        assert (low, high) == (exact.min(), exact.max())
        assert (dims, count) == (stats["dimensions"], stats["viable"])
        assert list(map(region, tiles)) == checked
        for i, j in product(range(5), repeat=2):
            assert sum(raw.contains(z, x + i, y + j) for z in tiles) == int(exact[i, j] >= 0)


def test_zero_difference_is_viable_in_both_checks():
    b = raw.BOX
    boxes, summary = report.sieve([{b: (0, "zero")}] * 20, b)
    assert boxes == [b] and summary["viable"] == 1
    assert audit.sweep([[(*region(b), 0)]] * 20, region(b))[-1] == [region(b)]
    assert not audit.disjoint([region(b)], [region(b)])


@pytest.mark.parametrize("change", [-1, 1])
def test_refuse_hole_or_overlap_per_founder(change):
    a, b, c, d = audit.FRAME
    x = 0.6
    end = x if change == -1 else math.nextafter(math.nextafter(x, 1), 1)
    with pytest.raises(ValueError, match="gap or overlap" if change == -1 else "incomplete path"):
        audit.sweep([[(a, x, c, d, 1), (end, b, c, d, -1)]], audit.FRAME)


def test_a_false_unchanged_corner_is_rejected(monkeypatch):
    monkeypatch.setattr(
        report, "run_path", lambda fn, row, m, f: (raw.BOX, int(m > raw.BOX[0]), "sample")
    )
    with pytest.raises(RuntimeError, match="corner"):
        report.partition(None, None, raw.BOX)


def test_all_five_delayed_examples_are_needed_with_this_remainder():
    areas = [audit.region(w["both"]) for w in EVIDENCE["delayed"]]
    domain = audit.region(EVIDENCE["remainder"])
    assert raw.index(areas[0][2]) - raw.index(areas[1][3]) - 1 == 32
    assert raw.index(areas[3][3]) - raw.index(areas[3][2]) + 1 == 6
    assert raw.index(areas[4][3]) - raw.index(areas[4][2]) + 1 == 26
    audit.cover([domain, *areas], audit.FRAME)
    for k in range(len(areas)):
        with pytest.raises(ValueError):
            audit.cover([domain, *areas[:k], *areas[k + 1 :]], audit.FRAME)


@pytest.mark.parametrize("idx", range(5))
def test_question_clock_and_receipts(idx):
    w = EVIDENCE["delayed"][idx]
    p, _ = unpack(bytes.fromhex("".join(w["pair"])))
    _, x, y = raw.fixture()
    i = w["model"]
    j = w["site"]
    audit.paired_ledger(p, y[i], j)
    frozen = x[(i + 10) % 20]
    assert audit.failure(p, y[i], frozen[:, 1] > frozen[:, 0]) == w["held"]
    for k, t in ((0, j + 4), (1, 0), (3, j), (5, j), (6, j)):
        changed = p.copy()
        changed[1, k, t] ^= True
        with pytest.raises(ValueError):
            audit.paired_ledger(changed, y[i], j)
    with pytest.raises(ValueError, match="no counterexample"):
        audit.failure(p[[0, 0]], y[i], frozen[:, 1] > frozen[:, 0])


def test_independent_positive_tiles_really_have_no_common_pair():
    left, right = [[audit.region(t) for t in EVIDENCE["immediate"][k]["tiles"]] for k in audit.SEEDS]
    assert len(left) == 42 and len(right) == 7 and audit.disjoint(left, right)
    a, b, c, d = left[0]
    assert not audit.disjoint(left, [*right, (b, b, d, d)])
    assert a <= b and c <= d
