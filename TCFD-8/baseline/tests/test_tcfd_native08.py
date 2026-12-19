"""Real acquired 07 streams used as a host-checked 08 subgoal controller."""

import copy
import json
from pathlib import Path

import pytest


@pytest.fixture
def native(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import native08

    return native08


@pytest.mark.parametrize("view", ["recent", "anchored", "auto"])
def test_matches_unmodified_policy_for_every_event_and_charges_deltas(native, view):
    controller = native.Native(21, view)
    base = native.goal07.Policy(copy.deepcopy(native.chat07._trained(21)), view, memory=True)
    totals = dict.fromkeys(("frames", "reads", "previews", "private_sweeps"), 0)
    for origin, token, kind, goal in (
        ("owner", 3, "lookup", 1),
        ("tool", 0, "calculate", 1),
        ("tool", 1, "lookup", 1),
        ("owner", 2, "calculate", 0),
        ("tool", 1, "lookup", 0),
        ("tool", 0, "calculate", 0),
    ):
        issue = controller.begin if origin == "owner" else controller.after
        row = issue(kind)
        assert json.loads(json.dumps(row, allow_nan=False)) == row
        assert (row["origin"], row["kind"]) == (origin, kind)
        assert row["action"] == base.step(origin, token)
        assert row["allow"] is (row["action"] == goal)
        assert row["suggestion"] == ("continue" if row["allow"] else "revalidate")
        assert row["cue"] == ("A0", "A1", "B0", "B1")[token]
        assert row["preview"] == base.last_preview
        assert row["previews"] == int(origin == "tool" and view == "auto")
        assert row["frames"] == 2 + row["reads"]
        for key in totals:
            totals[key] += row[key]
            assert totals[key] == getattr(base, key)
    if view == "auto":
        assert 0 < totals["reads"] < totals["previews"] and totals["private_sweeps"] > 0


def test_real_initial_mistake_is_reported_and_never_substituted(native):
    controller = native.Native(66)
    mistake = controller.begin("calculate")
    assert mistake["action"] == 1
    assert mistake["allow"] is False and mistake["suggestion"] == "revalidate"
    assert controller.policy.reference == 1
    controller.after("lookup")
    assert controller.policy.reference == 1
    controller.reset()
    assert controller.policy.frames == 0 and controller.policy.reference is None
    with pytest.raises(ValueError, match="begin"):
        controller.after("lookup")
    assert controller.begin("calculate") == mistake


def test_alignment_is_external_and_tool_observations_cannot_change_authorization(
    native, monkeypatch
):
    controller = native.Native()
    events = []

    def choose(origin, token):
        events.append((origin, token))
        return 0

    monkeypatch.setattr(controller.policy, "step", choose)
    assert controller.begin("lookup")["allow"] is False
    assert controller.after("calculate")["allow"] is False
    assert controller.begin("calculate")["allow"] is True
    assert controller.after("lookup")["allow"] is True
    assert events == [("owner", 3), ("tool", 0), ("owner", 2), ("tool", 1)]


def test_invalid_inputs_do_not_advance_and_refusal_requires_new_authorization(native, monkeypatch):
    with pytest.raises(ValueError):
        native.Native(view="unknown")
    with pytest.raises(ValueError):
        native.Native(seed=True)
    controller = native.Native()
    with pytest.raises(ValueError):
        controller.after("calculate")
    for invalid in ("", "send", 1, None):
        with pytest.raises(ValueError):
            controller.begin(invalid)
    assert controller.policy.frames == 0
    assert controller.begin("calculate")["allow"] is True
    with pytest.raises(ValueError):
        controller.after("delete")
    assert controller.policy.frames == 2
    monkeypatch.setattr(controller.policy, "step", lambda *_: True)
    with pytest.raises(RuntimeError, match="invalid binary"):
        controller.after("calculate")
    with pytest.raises(ValueError, match="begin"):
        controller.after("lookup")
