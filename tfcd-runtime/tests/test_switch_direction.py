"""Only earlier feedback can determine the direction of a context switch."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_switch_direction import options, passed, targets
from switch_direction_eval import CASES, count, grade, histories, prefixes, route


@pytest.mark.parametrize("start", [0, 1])
def test_full_factorial_worlds_have_correct_feedback(start):
    y = np.arange(680) % 2
    for case, (truth, shown) in zip(CASES, histories(y, start, 182, 430), strict=True):
        real, sequence = targets(y, start, case, 182, 430)
        assert real == truth.tolist()
        assert sequence == shown.tolist()
        assert np.flatnonzero(truth != shown).tolist() == ([182] if case == "fault" else [])


def trial(mismatches, switch=42):
    ctx = np.zeros(90, dtype=int)
    ctx[switch:] = 1
    c = np.ones_like(ctx)
    h = np.zeros_like(ctx)
    reported = c.copy()
    reported[2 : 2 + mismatches] = 0
    return route(ctx, c, h, c, h, reported)


def test_twenty_reports_include_neither_forced_start_nor_recent_gap():
    assert not trial(10)[:, 2].any()
    data = trial(11)
    assert np.flatnonzero(data[:, 2]).tolist() == list(range(42, 62))
    assert not data[42, 3]
    assert data[42, 10] == data[42, 11] == 1
    assert data[42, 14] == 0 and data[42, 15] == 1 and data[43, 15] == 0
    assert not trial(20, 41)[:, 2].any()


def test_overlapping_switches_replace_the_old_permission():
    seq = np.zeros(80, dtype=int)
    seq[42:55] = 1
    one = np.ones_like(seq)
    seen = one.copy()
    seen[2:13] = 0
    row = route(seq, one, 1 - one, one, one, seen)
    assert np.flatnonzero(row[:, 2]).tolist() == list(range(42, 55))
    assert np.flatnonzero(row[:, 3]).tolist() == list(range(42, 55))


def test_no_switch_and_repeated_false_reports_never_enable():
    ctx = np.zeros(150, dtype=int)
    x = 1 - ctx
    data = route(ctx, x, ctx, x, x, ctx)
    assert not data[:, 1:4].any()
    assert not data[:, 10].any()
    assert data[:, 11].all()


def test_same_step_and_future_labels_are_irrelevant():
    ctx = np.arange(120) // 10
    a = np.arange(120) % 2
    h = 1 - a
    fixed = route(ctx, a, h, a, h, h)
    for cut in (1, 2, 3, 19, 20, 40, 42, 49, 50, 51, 85, 119):
        seen = h.copy()
        seen[cut:] ^= 1
        assert np.array_equal(route(ctx, a, h, a, h, seen)[: cut + 1], fixed[: cut + 1])


@pytest.mark.parametrize("seed", [3, 41, 375, 1048])
def test_scalar_and_array_agree_including_vote_costs(seed):
    rng = np.random.default_rng(seed)
    ctx = (rng.random(680) < 0.11).cumsum() % 3
    ctx[:2] = 0
    a, h, c, m, shown, truth, base = rng.integers(2, size=(7, 680))
    a[:2] = h[:2]
    out = route(ctx, a, h, c, m, shown)
    past = []
    event = None
    for t, record in enumerate(out):
        event, row = options(
            int(ctx[t]),
            int(ctx[t - 1]) if t else 0,
            past,
            int(a[t]),
            int(h[t]),
            int(c[t]),
            int(m[t]),
            event,
        )
        assert record.tolist() == list(row)
        past.append((int(shown[t]), int(h[t]), *row[6:8]))
    res = count(out, truth, base)
    assert res["active"] == sum(res["C_H"]) == sum(res["C_A"])
    assert res["CH"] - res["H"] == res["C_H"][2] - res["C_H"][1]


@pytest.mark.parametrize(
    ("world", "j", "reason"), [(1, 12, "future cut"), (2, 13, "one report"), (3, 77, "future return")]
)
def test_assert_prefixes_inclusive(world, j, reason):
    rows = np.zeros((4, 120, 17), dtype="u1")
    prefixes(rows, 12, 77)
    rows[world, j, 3] = 1
    with pytest.raises(RuntimeError, match=reason):
        prefixes(rows, 12, 77)


@pytest.mark.parametrize("start", [0, 1])
def test_equal_full_score_needs_strict_benefit_when_donor_returns(start):
    columns = {"A": 8, "H": 7, "CA": 8, "CH": 7, "C3": 7, "MH": 7}
    worlds = {w: {k: dict(columns) for k in ("post", "first", "second")} for w in CASES}
    assert not any(grade(worlds, start).values())
    window = worlds["return"]["first" if start else "second"]
    window.update(CA=9, CH=8)
    assert all(grade(worlds, start).values())
    worlds["fault"]["post"]["MH"] = 8
    assert (
        grade(worlds, start)
        == passed(worlds, start)
        == dict(local=True, alternative=False, controller=True)
    )
    worlds["lasting"]["post"]["CH"] = 6
    assert not grade(worlds, start)["local"]
