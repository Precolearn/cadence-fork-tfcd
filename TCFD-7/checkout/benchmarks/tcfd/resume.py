"""Checkpoint a duel participant between episodes. Only load trusted checkpoints.

The caller tracks the number of completed cycles. The stream is deterministic, so
resuming skips those batches without replaying their outcomes through the agent.
"""

from __future__ import annotations

import importlib.util
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np

import cadence as cd

spec = importlib.util.spec_from_file_location("tcfd_duel", Path(__file__).with_name("duel.py"))
duel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(duel)
KIND = "tcfd-duel-checkpoint/1"


def _check(variant, seed, revisit, completed):
    if variant not in duel.ARMS or type(seed) is not int or seed < 0 or type(revisit) is not bool:
        raise ValueError("invalid duel variant, seed or revisit setting")
    if type(completed) is not int or not 1 <= completed <= sum(duel.LENGTHS):
        raise ValueError("expected the number of completed episodes")


def remaining(meta):
    """Yield the original (phase, batch) pairs following a loaded checkpoint."""
    _check(**meta)
    return islice(duel.stream(meta["seed"], meta["revisit"]), meta["completed"], None)


def _boundary(agent):
    work = agent.work
    if (
        agent.pending is not None
        or not work["executions"]
        or work["outcomes"] != work["executions"]
        or work["proposals"] != work["outcomes"] + 1
        or (agent.brain is not None and agent.brain.pending_feedback)
        or (agent.lm is not None and (agent.lm.pending is not None or agent.lm.context))
    ):
        raise ValueError("save only at a completed episode boundary")


def _reserve(agent):
    """Bind the saved efficacies to the entire frozen mask and its one-way read edges."""
    b = agent.brain
    idx, saved = agent.reserve.index, agent.reserve.saved
    expected = len(idx) if agent.variant == "reuse" else 0
    if saved.shape != (expected,) or not np.isfinite(saved).all():
        raise ValueError("wrong number of saved efficacies or nonfinite values")
    if not np.array_equal(np.sort(idx), np.flatnonzero(~b.learner.plastic_synapses)):
        raise ValueError("parked indices do not match the frozen synapses")
    c = b.connectome
    pre, post = c.pre[idx], c.post[idx]
    if idx.size:
        if agent.variant not in ("reuse", "prune") or b.recall is None:
            raise ValueError("this participant cannot have parked edges")
        ports = np.concatenate([c.populations[n] for n in ("history", "recall", "next")])
        if (
            not np.isin(pre, ports).all()
            or not np.isin(post, c.populations["association"]).all()
            or (b.learner.reverse[idx] >= 0).any()
            or b.brain.efficacy[idx].any()
        ):
            raise ValueError("expected silent, one-way read edges")
    return dict(index=idx, pre=pre, post=post, saved=saved)


def save(agent, path, *, seed, revisit, completed):
    """Write a new directory. Never replace an existing checkpoint or user file."""
    meta = dict(variant=agent.variant, seed=seed, revisit=revisit, completed=completed)
    _check(**meta)
    _boundary(agent)
    body = dict(meta=meta, work=agent.work)
    if agent.brain is not None:
        body["reserve"] = _reserve(agent)
    root = Path(path)
    root.mkdir(parents=True, exist_ok=False)
    if agent.lm is not None:
        import torch

        model = root / "lm.pt"
        torch.save(agent.lm.state_dict(), model)
    else:
        model = agent.brain.save(root / "brain.npz")
    # JSON stores the reserve in index order. Write the manifest last.
    cd.Receipt.build(KIND, body, [(model.name, model)]).write(root / "checkpoint.json")
    return root


def load(path):
    """Return (participant, meta) including optimizer, RNG and optional parked edges."""
    root = Path(path)
    manifest = root / "checkpoint.json"
    receipt = cd.Receipt.read(manifest)
    if receipt.kind != KIND:
        raise ValueError("unknown duel checkpoint format")
    body = receipt.body
    meta = body["meta"]
    _check(**meta)
    model = root / ("lm.pt" if meta["variant"] == "lm" else "brain.npz")
    ok, reason = cd.Receipt.verify(manifest, sources=[(model.name, model)])
    if not ok:
        raise ValueError(reason)
    agent = duel.Participant(meta["variant"], meta["seed"])
    agent.work = Counter(body["work"])
    if agent.lm is not None:
        import torch

        agent.lm.load_state_dict(torch.load(model, map_location="cpu", weights_only=True))
    else:
        agent.brain = cd.Brain.load(model, backend="cpu")
        bank = body["reserve"]
        agent.reserve.index = np.asarray(bank["index"], dtype=np.int64)
        agent.reserve.saved = np.asarray(bank["saved"], dtype=float)
        actual = _reserve(agent)
        if any(not np.array_equal(actual[k], bank[k]) for k in ("pre", "post", "index")):
            raise ValueError("parked edge endpoints do not match this topology")
    _boundary(agent)
    return agent, meta
