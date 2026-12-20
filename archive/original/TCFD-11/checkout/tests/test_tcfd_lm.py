"""Causality, reward ownership and saved continuation of the TCFD Transformer control."""

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
path = Path(__file__).resolve().parents[1] / "benchmarks/tcfd/tiny_lm.py"
spec = importlib.util.spec_from_file_location("tiny_lm", path)
assert spec and spec.loader
lm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lm)


def test_causal_prefix_and_rolling_observation_window():
    state = torch.get_rng_state()
    policy = lm.TinyLM(127)
    assert torch.equal(state, torch.get_rng_state())
    logits = policy.model((0, 1, 2, 3))
    assert logits.shape == (4, 8)
    alternate = policy.model((0, 1, 5, 4))
    torch.testing.assert_close(logits[:2], alternate[:2], atol=0, rtol=0)
    assert not torch.equal(logits[2:], alternate[2:])
    for token in (4, 5, 0, 1, 2):
        policy.sense(token)
    assert policy.issue(3, None) == int(logits[-1, 6:].argmax())
    assert policy.context == (0, 1, 2, 3)
    assert policy.ledger()["forward_tokens"] == 4


@pytest.mark.parametrize("reward", [-1.0, 1.0])
def test_only_the_executed_choice_owns_the_update(reward):
    policy = lm.TinyLM(83)
    reference = lm.TinyLM(83)
    policy.issue(2, None)
    action = policy.issue(4, 0.0)
    assert policy.ledger()["updates"] == 0
    policy.sense(3)
    policy.issue(4, reward)
    # The later cue and query are unavailable to the rewarded decision.
    paid_token = 6 + (action if reward > 0 else 1 - action)
    logits = reference.model((2, 4))[-1]
    (-logits.log_softmax(0)[paid_token]).backward()
    reference.optimizer.step()
    torch.testing.assert_close(policy.model.state_dict(), reference.model.state_dict())
    assert policy.ledger() == dict(
        parameters=2184,
        updates=1,
        forward_tokens=1 + 2 + 2 + 4,
        backward_tokens=2,
    )


def test_resume_pending_reward_and_probe_in_isolation(tmp_path):
    policy = lm.TinyLM(199)
    policy.issue(0, None)
    policy.issue(1, 1.0)
    policy.sense(3)
    snapshot = policy.state_dict()
    assert policy.probe(0) == int(policy.model((0,))[-1, 6:].argmax())
    torch.testing.assert_close(policy.state_dict(), snapshot, atol=0, rtol=0)
    next_action = policy.issue(4, -1.0)
    path = tmp_path / "lm.pt"
    torch.save(snapshot, path)
    resumed = lm.TinyLM(211)
    resumed.load_state_dict(torch.load(path, weights_only=True))
    assert resumed.issue(4, -1.0) == next_action
    assert policy.issue(5, 1.0, terminal=True) == resumed.issue(5, 1.0, terminal=True)
    torch.testing.assert_close(policy.state_dict(), resumed.state_dict(), atol=0, rtol=0)
    assert resumed.ledger()["updates"] == 3
    assert resumed.pending is None and resumed.context == ()
    with pytest.raises(ValueError, match="one outcome"):
        resumed.issue(0, -1.0)
    assert resumed.issue(0, None) == resumed.probe(0)


def test_invalid_input_cannot_consume_or_drop_feedback():
    policy = lm.TinyLM(101)
    policy.issue(1, None)
    snapshot = policy.state_dict()
    for token, reward in ((6, 1), (0, None), (3, float("nan"))):
        with pytest.raises(ValueError):
            policy.issue(token, reward)
        torch.testing.assert_close(policy.state_dict(), snapshot, atol=0, rtol=0)


def test_online_reward_can_reverse_a_previously_preferred_choice():
    policy = lm.TinyLM(239)
    first = policy.probe(0)
    for paid in (first, 1 - first):
        for _ in range(16):
            executed = policy.issue(0, None)
            policy.issue(5, 1.0 if executed == paid else -1.0, terminal=True)
        assert policy.probe(0) == paid
    assert policy.ledger()["updates"] == 32
