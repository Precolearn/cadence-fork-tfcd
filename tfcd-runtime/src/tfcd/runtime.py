"""Local, single-owner audit streams. Each connection has one role and one causal history."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import DATA, IMU_DIGEST, SOURCES, digest, programs
from .certificates import Array
from .discrete import VAULT, Relations
from .episodes import Episodes
from .intervention import Interventions
from .kinematics import AffineMotion
from .passive import Passive
from .safety import Guard, Limits
from .session import AuditSession

MODES = ("motor", "motion", "imu", "simulator", "isa", "vault", "shadow")
Record = dict[str, Any]
Handler = Callable[[Record], Record]


def _integer(value: object, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError("invalid integer")
    return value


def _check(item: Record, names: str) -> None:
    if set(item) != set(names.split()):
        raise ValueError("expected exactly these fields " + names)


def _array(values: object, width: int) -> Array:
    if (
        not isinstance(values, list)
        or len(values) != width
        or any(type(v) not in (float, int) for v in values)
    ):
        raise ValueError("invalid vector")
    data = np.array(values, np.float64)
    if not np.isfinite(data).all():
        raise ValueError("nonfinite vector")
    return data


@dataclass(frozen=True, slots=True)
class Settings:
    mode: str = "motor"
    seed: int = 200
    tau_us: int = 8000
    max_gap_us: int = 150000
    replay_steps: int = 0
    spent_pairs: int = 0
    atlas: str = ""
    shadow: Limits = field(default_factory=Limits)

    def __post_init__(self) -> None:
        if self.mode not in MODES or not isinstance(self.atlas, str):
            raise ValueError("invalid mode or atlas")
        _integer(self.seed, 200, 219)
        _integer(self.tau_us, 100, 10**6)
        _integer(self.max_gap_us, 1, 9_999_999)
        _integer(self.replay_steps, 0, 256)
        _integer(self.spent_pairs, 0, 2**32 - 1)
        if self.mode in ("isa", "vault") and not self.atlas:
            raise ValueError("discrete retrieval requires --atlas")
        if self.mode == "shadow" and self.tau_us * 1000 != self.shadow.tau_ns:
            raise ValueError("inconsistent freshness policy")

    @classmethod
    def load(
        cls, path: Path | None = None, *, mode: str | None = None, atlas: str | None = None
    ) -> Settings:
        args = {} if path is None else tomllib.loads(path.read_text(encoding="utf-8"))
        if mode is not None:
            args["mode"] = mode
        if atlas is not None:
            args["atlas"] = atlas
        if set(args) - {field.name for field in fields(cls)}:
            raise ValueError("unknown configuration field")
        safety = args.pop("shadow", {})
        if not isinstance(safety, dict) or set(safety) - {
            "rate_hz",
            "torque_nm",
            "speed_rad_s",
            "damping",
            "heartbeat_us",
        }:
            raise ValueError("unknown shadow limits")
        heartbeat = _integer(safety.pop("heartbeat_us", 20000), 1, 10**7)
        args["shadow"] = Limits(
            **safety,
            tau_ns=_integer(args.get("tau_us", 8000), 100, 10**6) * 1000,
            heartbeat_ns=heartbeat * 1000,
        )
        return cls(**args)


def _motor(settings: Settings) -> Handler:
    path = DATA / "models.bin"
    if digest(path) != SOURCES["models.bin"]:
        raise ValueError("changed model")
    model = np.fromfile(path, "<f8").reshape(20, 1346)[settings.seed - 200]
    host = AuditSession(model, tau_ns=settings.tau_us * 1000)

    def decide(item: Record) -> Record:
        _check(item, "x last_reward release_ns entered_ns stamp_ns")
        choice = host.observe(
            _array(item["x"], 4),
            item["last_reward"],
            release_ns=item["release_ns"],
            entered_ns=item["entered_ns"],
            stamp_ns=item["stamp_ns"],
        )
        if not choice.detached:
            host.update(replay=settings.replay_steps)
        data = asdict(choice)
        del data["raw"]
        return data

    return decide


def _motion() -> Handler:
    path = DATA / "affine.json"
    if digest(path) != SOURCES["affine.json"]:
        raise ValueError("changed motion coefficients")
    predictor = AffineMotion(np.array(json.loads(path.read_bytes())["weights"], np.float64))

    def rollout(item: Record) -> Record:
        _check(item, "position velocity previous commands")
        commands = item["commands"]
        if not isinstance(commands, list) or len(commands) not in (1, 2):
            raise ValueError("provide one or two planned commands")
        prediction = predictor.predict(
            _array(item["position"], 2)[None],
            _array(item["velocity"], 2)[None],
            _array(item["previous"], 2)[None],
            [_array(x, 2)[None] for x in commands],
        )
        return {"predicted_xy": prediction[0].tolist(), "steps": len(commands)}

    return rollout


def _select(s: Settings) -> Handler:
    if s.mode == "motion":
        return _motion()
    if s.mode == "motor":
        return _motor(s)
    if s.mode == "imu":
        sensor = Passive(DATA / "imu.npz", IMU_DIGEST, max_gap_ns=s.max_gap_us * 1000)

        def imu(item: Record) -> Record:
            _check(item, "g stamp_ns")
            return asdict(sensor.observe(_array(item["g"], 3), _integer(item["stamp_ns"], 0, 2**63 - 1)))

        return imu
    if s.mode == "simulator":
        agent = Interventions(s.seed, spent=s.spent_pairs)

        def simulate(item: Record) -> Record:
            _check(item, "x")
            request = agent.observe(_array(item["x"], 24))
            return dict(
                simulation_key=request.simulation_key,
                tier=request.tier.name,
                progress=request.progress,
                evidence=request.evidence,
                spent_pairs=request.authorized_pair_count,
            )

        return simulate
    if s.mode == "isa":
        relations = Relations.from_atlas(Path(s.atlas))

        def match(item: Record) -> Record:
            if set(item) == {"glosses", "names"}:
                return {"indices": relations.match_text(item["glosses"], item["names"]).tolist()}
            _check(item, "queries candidates")
            return {"indices": relations.match_isa(item["queries"], item["candidates"]).tolist()}

        return match
    if s.mode == "vault":
        episodes = Episodes.read(Path(s.atlas) / "vaults" / "vault_multidomain_L256.npz", VAULT)

        def recall(item: Record) -> Record:
            _check(item, "topic count")
            query = _array(item["topic"], episodes.keys.shape[1])
            ids = episodes.recall(query, _integer(item["count"], 1, 16))
            return {"indices": ids.tolist(), "tokens": episodes.tokens[ids].tolist()}

        return recall
    if s.mode != "shadow":
        raise ValueError("unknown stream")
    guard = Guard(s.shadow)

    def check(item: Record) -> Record:
        _check(
            item, "now_ns source_ns heartbeat_ns emergency manual curiosity torque speed measured_speed"
        )
        return asdict(guard.evaluate(**item))

    return check


def stream(settings: Settings) -> Handler:
    """One audit stream. The first exception retires the entire state."""
    if settings.mode in ("motor", "simulator"):
        programs()
    run = _select(settings)
    retired = False

    def process(item: Record) -> Record:
        nonlocal retired
        if retired:
            raise RuntimeError("retired stream")
        retired = True
        result = run(item)
        retired = False
        return {"mode": settings.mode, "physical_authority": False, **result}

    return process
