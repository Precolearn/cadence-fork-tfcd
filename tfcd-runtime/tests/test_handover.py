"""Exercise the information available at each transfer decision, including missing receipts."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_handover import equal_plan, picked
from handover_eval import MODES, Comparison, fixed_schedule, run
from paired_eval import donated
from quorum_scores import unpack


def test_every_phase_has_the_same_charge_without_a_gap_over_three():
    for phase in range(616):
        clock = sorted(fixed_schedule(phase))
        assert clock == equal_plan(phase)
        assert clock[:64] == list(range(64))
        assert len(clock) == 340
        assert np.diff([*clock, 680]).max() <= 3
    for bad in (-1, 616):
        with pytest.raises(RuntimeError, match="phase"):
            fixed_schedule(bad)


@pytest.mark.parametrize(("mode", "first"), [("recent", 5), ("settled", 7), ("window", 11)])
def test_first_decision_after_receipts_and_unresolved_disputes(mode, first):
    c, h = np.ones(24, dtype=int), np.zeros(24, dtype=int)
    chosen = picked(mode, c, h, c, c)
    assert np.flatnonzero(chosen)[0] == first
    missing = c.copy()
    missing[:4] = 0
    assert np.flatnonzero(picked(mode, c, h, missing, c))[0] == first + 4
    assert not any(picked(mode, c, h, h, c))


def test_agreement_still_occupies_a_recent_slot():
    c = np.ones(10, dtype=int)
    h = np.zeros_like(c)
    h[1:4] = 1
    assert picked("recent", c, h, c, c)[5:9].tolist() == [1, 1, 1, 0]
    h[1:4] = 0
    receipts = c.copy()
    receipts[1] = 0
    assert picked("recent", c, h, c, receipts)[6] == 0


@pytest.mark.parametrize(
    ("issued", "success", "inferred"), [(0, False, 1), (1, True, 1), (1, False, 0), (0, True, 0)]
)
def test_local_feedback_is_reconstructed_from_the_issued_action(issued, success, inferred):
    x = np.zeros(4)
    state = Comparison("shared" if issued else "local", [1] * 6)
    with pytest.raises(RuntimeError, match="early verdict"):
        state.accept(x, issued, success)
    assert [state.act(x) for _ in range(5)] == [issued] * 5
    state.accept(x, issued, success)
    state.act(x)
    assert state.local[-1] == inferred
    assert state.pending[0] == 2 * inferred - 1
    assert state.accepted == 1


@pytest.mark.parametrize("quota", [False, True])
def test_forked_future_does_not_change_the_past_or_the_donor(quota):
    rng = np.random.default_rng(8257)
    c = rng.integers(0, 2, 680)
    x = rng.normal(size=(680, 4))
    y = rng.integers(0, 2, 680)
    z = y.copy()
    z[160:] ^= 1

    def simulate(labels):
        return run((1, "fixed", "fixed", 0, 1, x, labels, None, c), quota=quota)

    rows = simulate(y)
    assert tuple(r["method"] for r in rows) == (MODES[:-1] if quota else MODES)
    base, truth = donated(rows[0])
    for row, alternate in zip(rows, simulate(z), strict=True):
        mask, observed = donated(row)
        for key in ("queries", "actions", "local"):
            assert np.array_equal(unpack(row, key)[:165], unpack(alternate, key)[:165])
        if quota or row["method"] == "paired":
            assert np.array_equal(mask, base)
            assert np.array_equal(observed[mask], truth[mask])
            assert row["local"] == rows[0]["actions"]
            assert row["votes"] == rows[0]["votes"]
        if quota:
            assert mask.sum() == 340
        local = unpack(row, "local")
        assert np.array_equal(unpack(row, "actions"), picked(row["method"], c, local, mask, observed))
    assert np.array_equal(c, unpack(rows[1], "actions"))
    assert rows[0]["actions"] != rows[1]["actions"]
