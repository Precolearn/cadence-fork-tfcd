"""History guarantees concern settled predictions, not future success."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_recent_confirmation import add, checklist, empty, exhaustive
from recent_confirmation_eval import CASES, METHODS, accounts, enough, evaluate, exhaust, uses
from switch_direction_eval import route


def test_complete_truth_table():
    assert exhaust() == exhaustive() == [65536, 589824, 4127]


@pytest.mark.parametrize(
    ("q", "h", "ok"),
    [(6, 3, True), (5, 0, False), (8, 6, False), (8, 5, True), (7, 5, False), (0, 0, False)],
)
def test_separate_absolute_and_relative_majorities(q, h, ok):
    assert enough(q, h) is ok


def trial():
    ctx = np.zeros(100, dtype=int)
    ctx[42:] = 1
    count = np.arange(len(ctx))
    donor = np.ones_like(ctx)
    local = 1 - donor
    seen = np.where(count < 34, 0, 1)
    out = route(ctx, donor, local, donor, local, seen)
    return out, seen


def test_corrected_vote_must_come_first():
    out, seen = trial()
    choices, q, h = uses(out, seen)
    assert q[42] == 8 and h[42] == 0
    assert choices[42, 0] and choices[61, 0] and not choices[62, 0]
    assert not choices[42, 8]
    changed = seen.copy()
    changed[42:] = 0
    flags, _, _ = uses(out, changed)
    assert flags[42, 0] and flags[44, 0] and not flags[45, 0]
    assert np.array_equal(flags[:43], choices[:43])


def test_earliest_eligible_moment_excludes_two_forced_actions():
    out, seen = trial()
    seen[:] = 1
    flags, _, _ = uses(out, seen)
    assert flags[10, 2] and not flags[:10, 2].any()
    assert not flags[:42, 1].any()


def test_actual_label_may_refute_unanimous_recent_history():
    out, seen = trial()
    truth = seen.copy()
    truth[42] = 0
    flags, _, _ = uses(out, seen)
    mask = np.arange(100) == 42
    row = accounts(out, truth, flags, mask)
    assert row["CH"] == [0, 1, 0, 1, 0, 0] and row["H"] == 1


@pytest.mark.parametrize("seed", [4, 68, 125])
def test_streaming_history_matches_prefix_arrays(seed):
    rng = np.random.default_rng(seed)
    h, a, c, m, y, truth = rng.integers(2, size=(6, 680))
    ctx = np.cumsum(rng.random(680) < 0.08) % 3
    ctx[:2] = 0
    a[:2] = h[:2]
    out = route(ctx, a, h, c, m, y)
    flags, q, u = uses(out, y)
    res = empty()["return"]
    for t, (observed, donor_count, local_count) in enumerate(checklist(out.tolist(), y.tolist())):
        assert flags[t].tobytes() == observed
        assert (q[t], u[t]) == (donor_count, local_count)
        if t >= 60:
            add(res, observed, out[t].tolist(), truth[t])
    assert res == accounts(out, truth, flags, np.arange(680) >= 60)


def test_replacement_uses_its_own_base_and_requires_strict_return():
    cells = {name: dict(H=4, A=5, **{k: [5] for k in METHODS}) for name in (*CASES, "aligned", "away")}
    assert evaluate(cells)["specific"] and not evaluate(cells)["CA"]
    cells["fixed"]["MH"] = [6]
    assert evaluate(cells)["CH"] and not evaluate(cells)["specific"]
    cells["aligned"]["CH"] = [4]
    assert not evaluate(cells)["CH"]


def test_full_sample_is_not_required_for_early_decision():
    data, y = trial()
    whole = uses(data, y)[0]
    for t in (1, 2, 3, 4, 8, 9, 10, 41, 42, 43, 60, 61, 62, 94):
        assert np.array_equal(uses(data[: t + 1], y[: t + 1])[0], whole[: t + 1])
