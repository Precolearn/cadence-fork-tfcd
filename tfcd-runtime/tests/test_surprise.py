"""Test the original reward trigger separately from removal of context switching."""

import sys
from pathlib import Path

import numpy as np
import pytest

from tfcd.artifacts import fixture
from tfcd.session import LIBRARY, native

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from capacity_build import sources
from check_expiry import Host
from check_surprise import previous_state, summarize, triggers
from surprise_eval import LAYOUTS, MODES, isolate, score, totals


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("mode", MODES)
def test_only_the_eligibility_guard_can_change(layout, mode):
    actor, control = sources(layout)
    x, y = isolate(layout, mode)
    assert control == y
    delta = [a for a, b in zip(actor.splitlines(), x.splitlines(), strict=True) if a != b]
    if mode == "both":
        assert not delta
    else:
        assert len(delta) == 1 and delta[0].strip().startswith("if wrong")
        assert "if wrong || self.ans.mode" in x and "stimulus = (if wrong" in x


@pytest.mark.parametrize(("hit", "sign", "allowed"), [(True, -1, "success"), (False, 1, "failure")])
def test_strict_signed_thresholds_and_inclusive_fast_gate(hit, sign, allowed):
    for mode in MODES:
        active = mode in ("both", allowed)
        assert triggers("native", mode, hit, 0.201 * sign, 0.0, 0.4) == active
        assert not triggers("native", mode, hit, 0.2 * sign, 0.0, 0.4)
        assert not triggers("native", mode, hit, -0.201 * sign, 0.0, 0.4)
        assert triggers("dual64", mode, hit, 0.9 * sign, 0.0, 0.02999) == active
        assert not triggers("dual64", mode, hit, 1.0 * sign, 1.1, 0.03)
        assert triggers("dual64", mode, hit, 1.01 * sign, 1.1, 0.03) == active
        assert not triggers("dual64", mode, hit, 1.01 * sign, 1.0999, 0.03)


def test_first_counted_switch_belongs_to_previous_outcome():
    truth = "0" * 680
    action = "0" * 59 + "1" + "0" * 620
    context = "0" * 60 + "1" + "0" * 619
    case = dict(action=action, context=context, hold=truth)
    assert score(case, truth, truth, True) == (620, 680, 1, 1, [20] * 4)


def test_wire_offsets_are_validated_before_considering_votes():
    m, x, y = fixture()
    h = Host(native(LIBRARY), m[0], x[0], y[0])
    h.next(0, None, "timely")
    h.next(1, h.frame[11], "timely")
    b = h.state()
    a = h.frame[11]
    votes, _, _ = previous_state(b, "native", x[0, 1], 1, a)
    assert np.isfinite(votes).all()
    with pytest.raises(ValueError, match="wire alignment"):
        previous_state(b, "native", x[0, 1] + 1.0, 1, a)
    with pytest.raises(ValueError, match="wire header"):
        previous_state(b, "native", x[0, 1], 1, 1 - a)
    with pytest.raises(ValueError, match="tick"):
        h.next(681, a, "timely")


@pytest.mark.parametrize("track", ["real", "repeat", "third", "margin", "founders"])
def test_two_factor_comparison_includes_unchanged_baseline_and_full_switch_removal(track):
    labels = "0" * 680
    sample = {}
    for name, count in zip(
        ["both", "failure", "success", "neither", "knn48", "knn64"], [4, 2, 8, 5, 1, 3], strict=True
    ):
        sample[name] = dict(action="0" * (680 - count) + "1" * count, hold=labels)
        if name in MODES:
            sample[name]["context"] = labels
    group = [dict(truth=labels, target=labels, paths=sample)] * 20
    report = totals(group, track)
    assert report == summarize(group, track)
    assert report["delta"] == 40 and report["interaction"] == 20
    assert report["passed"] == (track in ("margin", "founders"))
