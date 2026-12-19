"""TCFD checkpoint boundaries, dormant synapse identity and exact continuation."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import cadence as cd

path = Path(__file__).resolve().parents[1] / "benchmarks/tcfd/resume.py"
spec = importlib.util.spec_from_file_location("tcfd_resume", path)
assert spec and spec.loader
resume = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resume)
duel = resume.duel
TRIALS = [(2 + i % 2, 4, i % 2) for i in range(12)]


def parked(variant):
    agent = duel.Participant(variant, 5)
    agent.brain = agent.brain.grow(**duel.life.RECALL)
    agent.cycle(TRIALS)
    # Exercise the park operation directly without relying on a long training schedule.
    if not agent.reserve.index.size:
        event = agent.reserve.change(agent.brain, 0, len(TRIALS), variant == "reuse")
        assert event["kind"] == "park" and event["nonzero"]
    return agent


@pytest.mark.parametrize("variant", ["reuse", "prune"])
def test_parked_topology_restores_and_resumes(variant, tmp_path):
    original = parked(variant)
    path = resume.save(original, tmp_path / "parked", seed=5, revisit=True, completed=1)
    twin, meta = resume.load(path)
    assert meta == dict(variant=variant, seed=5, revisit=True, completed=1)
    assert list(resume.remaining(meta)) == list(duel.stream(5, True))[1:]
    idx = original.reserve.index.copy()
    saved = original.reserve.saved.copy()
    np.testing.assert_array_equal(twin.reserve.index, idx)
    np.testing.assert_array_equal(twin.reserve.saved, saved)
    for agent in (original, twin):
        assert not agent.brain.learner.plastic_synapses[idx].any()
        assert not agent.brain.brain.efficacy[idx].any()
        event = agent.reserve.change(agent.brain, 4, len(TRIALS), variant == "reuse")
        if variant == "reuse":
            assert event["kind"] == "restore" and event["nonzero"]
            assert agent.brain.learner.plastic_synapses[idx].all()
            np.testing.assert_array_equal(agent.brain.brain.efficacy[idx], saved)
        else:
            assert event is None and not saved.size
    np.testing.assert_equal(original.cycle(TRIALS), twin.cycle(TRIALS))
    np.testing.assert_array_equal(original.brain.brain.weights, twin.brain.brain.weights)
    assert original.old_skill() == twin.old_skill()


def test_reject_wrong_endpoints_even_with_consistent_digest(tmp_path):
    path = resume.save(parked("reuse"), tmp_path / "run", seed=5, revisit=False, completed=1)
    manifest = path / "checkpoint.json"
    receipt = cd.Receipt.read(manifest)
    receipt.body["reserve"]["pre"][0] += 1
    model = path / "brain.npz"
    cd.Receipt.build(receipt.kind, receipt.body, [(model.name, model)]).write(manifest)
    with pytest.raises(ValueError, match="endpoints"):
        resume.load(path)


def test_no_overwrite_or_unsettled_checkpoint(tmp_path):
    agent = duel.Participant("mature", 5)
    meta = dict(seed=5, revisit=False, completed=1)
    agent.cycle([(None, 0, 0)])
    path = resume.save(agent, tmp_path / "run", **meta)
    with pytest.raises(FileExistsError):
        resume.save(agent, path, **meta)
    twin, _ = resume.load(path)
    np.testing.assert_equal(agent.cycle(TRIALS), twin.cycle(TRIALS))
    agent.execute(agent.issue(1), 1)
    with pytest.raises(ValueError, match="boundary"):
        resume.save(agent, tmp_path / "pending", **meta)
    assert not (tmp_path / "pending").exists()
    (path / "brain.npz").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="manifest"):
        resume.load(path)


def test_lm_weights_and_optimizer_continue(tmp_path):
    torch = pytest.importorskip("torch")
    agent = duel.Participant("lm", 5)
    agent.cycle(TRIALS[:3])
    path = resume.save(agent, tmp_path / "run", seed=5, revisit=False, completed=1)
    twin, _ = resume.load(path)
    assert agent.cycle(TRIALS[3:6]) == twin.cycle(TRIALS[3:6])
    torch.testing.assert_close(agent.lm.state_dict(), twin.lm.state_dict(), rtol=0, atol=0)
