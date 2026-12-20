"""Observe actual Cadence outcomes. No external search or language model."""

import numpy as np
import pytest

from benchmarks.tcfd import native08, native11


@pytest.mark.parametrize("view", ["recent", "anchored", "dense"])
def test_dense_and_controls_match_08(view):
    base = native08.Native(21, "auto" if view == "dense" else view)
    agent = native11.Native11(21, view)
    for kind in ("lookup", "calculate", "lookup"):
        for action, observation in (("begin", kind), ("after", "calculate"), ("after", "lookup")):
            row = getattr(agent, action)(observation)
            original = getattr(base, action)(observation)
            assert {key: row[key] for key in original} == original
            assert row["suppressions"] == 0


def test_receipts_match_real_issuer_calls(monkeypatch):
    agent = native11.Native11(21)
    sent = []
    original = native11.goal07._Issuer.resend

    def emit(issuer, stream):
        sent.append(1)
        return original(issuer, stream)

    monkeypatch.setattr(native11.goal07._Issuer, "resend", emit)
    turns = []
    for _ in range(native11.HEARTBEAT + 1):
        agent.begin("lookup")
        row = agent.after("lookup")
        turns.append(row)
        assert row["frames"] == 2 + row["reads"]
        assert row["reads"] + row["suppressions"] <= 1
        if row["suppressions"]:
            assert row["private_sweeps"] == row["previews"] == 0
            assert row["settled"] in (0, 1)
            assert row["action"] == agent.policy.reference
    assert turns[0]["trigger"] == "novelty"
    assert turns[-1]["trigger"] == "heartbeat"
    assert agent.policy.suppressions == native11.HEARTBEAT - 1
    assert agent.policy.reads == len(sent) == sum(t["reads"] for t in turns) > 0
    assert agent.policy.reads < len(turns)
    assert agent.after("calculate")["trigger"] == "conflict"
    agent.reset()
    assert agent.violations == agent.policy.suppressions == agent.policy.reads == 0
    with pytest.raises(ValueError, match="begin"):
        agent.after("lookup")


def test_wrong_owner_reference_is_not_corrected_by_scorer():
    agent = native11.Native11(66)
    first = agent.begin("calculate")
    assert first["violation"] and agent.violations == 1
    assert agent.policy.reference == 1
    agent.after("lookup")
    row = agent.after("lookup")
    assert row["action"] == 1 and row["trigger"] == "reuse"
    assert row["violation"] and not row["allow"]


@pytest.mark.parametrize("seed", [21, 32, 57, 66])
def test_router_real_supervised_fidelity(seed):
    router = native11.Router(seed)
    assert 0 < router.lessons <= 128
    assert [router.choose(k, r) for k in (False, True) for r in (False, True)] == [
        False,
        False,
        True,
        False,
    ]
    assert router.calls == 4


def test_router_motor_readout_without_hidden_rule(monkeypatch):
    router = native11.Router()
    monkeypatch.setattr(router.brain, "predict", lambda _: np.array([0]))
    assert not router.choose(True, False)
    with pytest.raises(ValueError):
        router.choose(1, False)
    assert router.calls == 1
