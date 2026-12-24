from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from cadence import Brain

from geom import FrozenBurgBath, insert_online_burg_lohe, pad_sphere, solve_burg_logdet_lohe

CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


@dataclass(frozen=True)
class BrainSpec:
    inputs: int
    actions: int
    arousal: bool
    memory_choice: bool
    surprise: bool
    seed: int


@dataclass(frozen=True)
class BridgeSpec:
    kind: str
    dim: int
    solve_steps: int
    insert_steps: int


@dataclass(frozen=True)
class DeployConfig:
    host: str
    deadline_ms: float
    io: str
    actuator: str
    brain: BrainSpec
    bridge: BridgeSpec

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> DeployConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw["host"] != "desktop":
            raise ValueError("this runtime ships only the desktop host")
        if raw["io"] != "none":
            raise ValueError("this runtime ships with io=none")
        if raw["actuator"] != "fail_closed":
            raise ValueError("this runtime ships with actuator=fail_closed")
        if raw["brain"]["memory_choice"]:
            raise ValueError("memory_choice stays off: reversal lock is unresolved")
        return cls(
            host=raw["host"],
            deadline_ms=float(raw["deadline_ms"]),
            io=raw["io"],
            actuator=raw["actuator"],
            brain=BrainSpec(**raw["brain"]),
            bridge=BridgeSpec(**raw["bridge"]),
        )


class ActuatorGate:
    def __init__(self, policy: str, io: str) -> None:
        self.policy = policy
        self.io = io

    def emit(self, action: int) -> None:
        raise RuntimeError(
            f"actuator emit refused: policy={self.policy} io={self.io} action={action}"
        )


class TfcdRuntime:
    def __init__(self, config: DeployConfig | None = None) -> None:
        self.config = config or DeployConfig.load()
        spec = self.config.brain
        self.brain = Brain.compose(
            spec.inputs,
            spec.actions,
            arousal=spec.arousal,
            memory_choice=spec.memory_choice,
            surprise=spec.surprise,
            seed=spec.seed,
        )
        self.gate = ActuatorGate(self.config.actuator, self.config.io)
        self.bath: FrozenBurgBath | None = None
        self._anchors: np.ndarray | None = None

    def live(self, observation: np.ndarray, reward: float | None = None) -> int:
        obs = np.asarray(observation, dtype=np.float64).reshape(1, -1)
        if reward is None:
            raw = self.brain.live(obs)
        else:
            raw = self.brain.live(obs, reward=np.array([float(reward)]))
        return int(np.asarray(raw).reshape(-1)[0])

    def association(self, observation: np.ndarray) -> np.ndarray:
        phase = self.brain.imagine([np.asarray(observation, dtype=np.float64).reshape(1, -1)])[0]
        act = np.asarray(phase.state.activation, dtype=np.float64).reshape(-1)
        return act[self.brain.association_index]

    def fit_bath(self, probes: list[np.ndarray]) -> FrozenBurgBath:
        held = np.stack([pad_sphere(self.association(p), self.config.bridge.dim) for p in probes])
        _, bath = solve_burg_logdet_lohe(
            held @ held.T,
            self.config.bridge.dim,
            steps=self.config.bridge.solve_steps,
            seed=self.config.brain.seed,
        )
        self.bath = bath
        self._anchors = bath.z_anc.copy()
        return bath

    def bridge(self, observation: np.ndarray) -> np.ndarray:
        if self.bath is None or self._anchors is None:
            raise RuntimeError("fit_bath before bridge")
        query = pad_sphere(self.association(observation), self.config.bridge.dim) @ self.bath.z_anc.T
        inserted = np.asarray(
            insert_online_burg_lohe(query, self.bath, steps=self.config.bridge.insert_steps),
            dtype=np.float64,
        ).reshape(-1)
        drift = float(np.max(np.abs(self.bath.z_anc - self._anchors)))
        if drift != 0.0:
            raise RuntimeError(f"anchor drift {drift}")
        return inserted

    def emit(self, action: int) -> None:
        self.gate.emit(action)
