"""The shared readout must not get credit for a decision made after its label arrived."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from availability_eval import NAMES, compare, reconstruct
from check_substitution import route
from handover_eval import fixed_schedule
from quorum_eval import pack


def sample(case, change=680):
    lag = 8 if case == "late" else 4
    rng = np.random.default_rng(135)
    signals = {
        k: rng.integers(0, 2, 680) for k in ("short", "local", "dual", "early", "matched", "native")
    }
    ask = np.zeros(680, dtype=int)
    ask[sorted(fixed_schedule(2))] = 1
    reports = rng.integers(0, 2, 680)
    reports[change:] ^= 1
    for name in ("short", "dual", "early"):
        signals["use_" + name] = route(signals[name], signals["local"], ask, reports, lag)
    return dict(
        case=case,
        actions={k: pack(v) for k, v in signals.items()},
        queries=pack(ask),
        labels=pack(ask * reports),
    ), signals


@pytest.mark.parametrize(("case", "lag"), [("even", 4), ("late", 8)])
def test_first_five_returns_and_unchanged_prefix(case, lag):
    row, p = sample(case)
    v, count, mask, y, _ = reconstruct(row)
    branches = reconstruct(sample(case, 30)[0])[0]
    assert np.array_equal(v[:, : 31 + lag], branches[:, : 31 + lag])
    assert count[: lag + 1].sum() == 0
    assert count[lag + 4] == 4 and count[lag + 5] == 5
    local = v[NAMES.index("both")]
    assert np.array_equal(local, p["use_short"])
    assert np.any(local != p["local"])
    for k in ("dual", "matched", "native", "early"):
        expected = route(p[k], local, mask, y, lag)
        expected[: lag + 5] = p[k][: lag + 5]
        assert np.array_equal(v[NAMES.index(k)], expected)
    assert np.array_equal(v[NAMES.index("cold")][lag + 5 :], local[lag + 5 :])


def test_equal_candidates_are_not_skipped_in_the_three_receipt_history():
    yes = np.ones(18, dtype=int)
    other = yes.copy()
    other[[0, 5, 6, 7, 8]] = 0
    choice = compare(yes, other, yes, yes, 4)
    assert choice[5] == 1 and choice[8] == 0
    ignored = yes.copy()
    ignored[1:4] = 0
    assert compare(yes, other, ignored, yes, 4)[8] == 1


def test_swapped_historical_pick_and_missing_query_are_rejected():
    row, _ = sample("even")
    row["actions"]["use_short"] = "00" * 85
    with pytest.raises(ValueError, match="prior policy"):
        reconstruct(row)
    row, _ = sample("even")
    row["queries"] = "00" * 85
    with pytest.raises(ValueError, match="budget"):
        reconstruct(row)
