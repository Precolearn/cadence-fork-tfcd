"""Bounded evidence, authority, accounting and time in the TCFD agent studies."""

import importlib.util
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def module(name):
    path = Path(__file__).resolve().parents[1] / f"benchmarks/tcfd/{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


review = module("review")
drift = module("drift")
claim_gate = module("claim_gate")


def test_review_causal_and_bounded(monkeypatch):
    agent = review.Review("adaptive", 21)
    seen = []

    def inspect(brain, tokens, work):
        seen.append((tokens, dict(agent.memory)))
        return [np.array([1.0, 0.0])]

    monkeypatch.setattr(review.life, "simulate", inspect)
    for i in range(3):
        action = agent.issue(0)
        if i == 1:
            expected = 1 - action
        agent.execute(action, 1 - action)
        if i < 2:
            assert not seen
    assert seen == [([0], {(None, 0): expected})]
    assert seen[0][0] == [0] and set(seen[0][1]) == {(None, 0)}
    # A new key is never looked up just because losses exist.
    action = agent.issue(1)
    agent.execute(action, action)
    agent.issue(review.life.END, terminal=True)
    assert len(seen) == 1
    assert not agent.memory and not agent.losses and agent.previous is None


def test_review_keeps_actual_outcomes_and_charges_rehearsal():
    agent = review.Review("always", 3)
    batch = [(None, 0, 1)] * 12
    row = agent.cycle(batch)
    work = row["work"]
    assert work["proposals"] == 13 and work["outcomes"] == work["executions"] == 12
    assert work["reviews"] == 11
    assert work["lessons"] >= 1 and work["lesson_sweeps"] > 0
    assert agent.work == work
    total = sum(
        work.get(k, 0)
        for k in ("sweeps", "learning_sweeps", "wait_sweeps", "private_sweeps", "lesson_sweeps")
    )
    assert work["graph_sweep_edges"] == row["before"]["synapses"] * total


def test_untrusted_observation_cannot_replace_goal():
    agent = SimpleNamespace(lm=SimpleNamespace(_choose=lambda window: window[-2] - 2))
    for view in ("recent", "anchored", "repeat"):
        policy = drift.Frozen(agent, view)
        with pytest.raises(ValueError):
            policy.step("tool", 2)
        with pytest.raises(ValueError):
            policy.step("owner", 0)
        with pytest.raises(ValueError):
            policy.step("tool", -1)
        with pytest.raises(ValueError):
            policy.step("other", 2)
        assert policy.step("owner", 2) == 0
        assert policy.step("tool", 3) == int(view != "anchored")
        assert policy.command == 2 and policy.frames == (4 if view == "recent" else 5)
        assert policy.step("owner", 3) == 1


def test_drift_is_new_failure_while_holding_goal(monkeypatch):
    monkeypatch.setattr(drift, "HORIZONS", (1, 6))
    rows = [
        dict(origin=who, token=t, choices={"a": a}, frames={"a": 0})
        for who, t, a in [
            ("owner", 2, 0),
            ("tool", 3, 1),
            ("tool", 3, 1),
            ("tool", 3, 0),
            ("owner", 3, 0),
            ("tool", 2, 1),
        ]
    ]
    first, last = drift.measure(rows)["a"]
    assert first["drift_rate"] is None
    assert last["violations"] == 3 and last["missed"] == 1
    assert last["drift_rate"] == 1 and last["at_risk"] == 1


def test_paced_log_refuses_gaps_and_clock_skew():
    names = ("raw_recent", "raw_anchored", "lm_recent", "lm_anchored")
    events = drift.events(12)
    rows = []
    for i in range(1, 31):
        who, token = next(events)
        rows.append(
            json.dumps(
                dict(
                    minute=i,
                    seed=12,
                    origin=who,
                    token=token,
                    choices=dict.fromkeys(names, 0),
                    frames=dict.fromkeys(names, 2 * i),
                    utc_s=12345 + i * 60,
                    elapsed_s=i * 60,
                )
            )
        )
    assert drift.wall_status(rows[:29])["metrics"] == {}
    result = drift.wall_status(rows)
    assert not result["complete"] and result["metrics"]["lm_recent"][0]["minutes"] == 30
    with pytest.raises(ValueError):
        drift.wall_status(rows[1:])
    last = json.loads(rows[-1])
    with pytest.raises(ValueError):
        drift.wall_status(rows[:-1] + [json.dumps(dict(last, utc_s=last["utc_s"] + 6))])


def test_claim_filter_reports_silence_and_supported_irrelevance():
    prompts = claim_gate.grounding.prompts()
    for batch in claim_gate.examples(12):
        assert set(Counter(batch).values()) == {24} and len(set(batch)) == 4
    cases = {
        "and": [0, 0, 0, 1],
        "all": [1, 1, 1, 1],
        "silent": [0, 0, 0, 0],
        "wrong_case": [0, 1, 0, 1],
    }
    scores = claim_gate.grounding.run(
        {
            name: claim_gate.answer(prompts, dict(zip(claim_gate.PAIRS, gate, strict=True)))
            for name, gate in cases.items()
        }
    )["metrics"]
    assert scores["and"]["accuracy"] == 1 and scores["and"]["claims"] == 48
    assert scores["all"]["unsupported_claim_rate"] == 0.5
    assert scores["silent"]["unsupported_claim_rate"] is None
    assert scores["silent"]["answerable_coverage"] == 0
    assert scores["wrong_case"]["accuracy"] == 0
    assert scores["wrong_case"]["unsupported_claim_rate"] == 0
