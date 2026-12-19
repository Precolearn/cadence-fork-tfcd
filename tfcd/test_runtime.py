from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from geom import insert_online_burg_lohe, pad_sphere, solve_burg_logdet_lohe
from runtime import DeployConfig, TfcdRuntime


def test_config_locks_user_choices() -> None:
    cfg = DeployConfig.load()
    assert cfg.host == "desktop"
    assert cfg.deadline_ms == 20.0
    assert cfg.io == "none"
    assert cfg.actuator == "fail_closed"
    assert cfg.brain.memory_choice is False


def test_bath_insert_does_not_move_anchors() -> None:
    rng = np.random.default_rng(0)
    held = rng.normal(size=(6, 8))
    held = held / np.linalg.norm(held, axis=1, keepdims=True)
    _, bath = solve_burg_logdet_lohe(held @ held.T, dim=8, steps=25, seed=0)
    before = bath.z_anc.copy()
    insert_online_burg_lohe(held[:2] @ bath.z_anc.T, bath, steps=20)
    assert float(np.max(np.abs(bath.z_anc - before))) == 0.0


def test_runtime_refuses_actuator_and_keeps_memory_choice_off() -> None:
    runtime = TfcdRuntime()
    action = runtime.live(np.array([[1.0, 0.0, 0.0, 0.0]]))
    assert action in (0, 1)
    assert runtime.brain.memory_choice is False
    with pytest.raises(RuntimeError, match="actuator emit refused"):
        runtime.emit(action)
    runtime.fit_bath(
        [
            np.array([[1.0, 0.0, 0.0, 0.0]]),
            np.array([[0.0, 1.0, 0.0, 0.0]]),
            np.array([[1.0, 0.0, 0.2, 0.1]]),
        ]
    )
    before = runtime.bath.z_anc.copy()
    mapped = runtime.bridge(np.array([[0.0, 1.0, 0.1, 0.0]]))
    assert mapped.shape == (runtime.config.bridge.dim,)
    assert float(np.max(np.abs(runtime.bath.z_anc - before))) == 0.0
    assert pad_sphere(np.zeros(4), 8)[0] == 1.0
