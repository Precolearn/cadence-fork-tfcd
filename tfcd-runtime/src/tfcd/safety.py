"""Shadow safety envelope. Output is never an arm token or a device command."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum


class Disposition(StrEnum):
    OFF = "off"
    REVIEW = "review"
    DAMP = "damp"
    TRIPPED = "tripped"
    RATE_LIMIT = "rate_limit"
    TAKEOVER = "takeover"


@dataclass(frozen=True, slots=True)
class Limits:
    rate_hz: int = 0
    torque_nm: float = 0.0
    speed_rad_s: float = 0.0
    damping: float = 0.0
    tau_ns: int = 8_000_000
    heartbeat_ns: int = 20_000_000

    def __post_init__(self) -> None:
        if (
            type(self.rate_hz) is not int
            or not 0 <= self.rate_hz <= 1_000_000
            or any(
                type(x) not in (float, int) or not math.isfinite(x) or x < 0
                for x in (self.torque_nm, self.speed_rad_s, self.damping)
            )
            or any(type(x) is not int or x <= 0 for x in (self.tau_ns, self.heartbeat_ns))
        ):
            raise ValueError("invalid shadow actuator envelope")


@dataclass(frozen=True, slots=True)
class Shadow:
    state: Disposition
    torque_nm: float = 0.0
    speed_rad_s: float = 0.0

    @property
    def physical_authority(self) -> bool:
        return False


class Guard:
    """Local policy for simulated commands. A trip permanently retires this instance."""

    def __init__(self, limits: Limits = Limits()) -> None:
        self.limits = limits
        self._latched = False
        self._clock = -1
        self._sent: int | None = None

    def stop(self) -> Shadow:
        self._latched = True
        return Shadow(Disposition.TRIPPED)

    def evaluate(
        self,
        now_ns: int,
        *,
        source_ns: int | None,
        heartbeat_ns: int | None,
        emergency: bool = True,
        manual: bool = True,
        curiosity: bool = True,
        torque: float = 0.0,
        speed: float = 0.0,
        measured_speed: float = 0.0,
    ) -> Shadow:
        if self._latched or emergency is not False:
            return self.stop()
        if manual is not False:
            self._latched = True
            return Shadow(Disposition.TAKEOVER)
        cap = self.limits
        if (
            type(now_ns) is not int
            or now_ns <= self._clock
            or type(heartbeat_ns) is not int
            or not 0 <= heartbeat_ns <= now_ns
            or now_ns - heartbeat_ns > cap.heartbeat_ns
            or (source_ns is not None and (type(source_ns) is not int or not 0 <= source_ns <= now_ns))
            or not all(
                type(v) in (int, float) and math.isfinite(v) for v in (torque, speed, measured_speed)
            )
        ):
            return self.stop()
        self._clock = now_ns
        if cap.speed_rad_s > 0 and abs(measured_speed) > cap.speed_rad_s:
            return self.stop()
        if curiosity is not False or min(cap.rate_hz, cap.torque_nm, cap.speed_rad_s) <= 0:
            return Shadow(Disposition.OFF)
        if self._sent is not None and (now_ns - self._sent) * cap.rate_hz < 10**9:
            return Shadow(Disposition.RATE_LIMIT)
        self._sent = now_ns
        if source_ns is None or now_ns - source_ns > cap.tau_ns:
            damp = min(cap.torque_nm, max(-cap.torque_nm, -cap.damping * measured_speed))
            return Shadow(Disposition.DAMP, damp, 0.0)
        return Shadow(
            Disposition.REVIEW,
            min(cap.torque_nm, max(-cap.torque_nm, torque)),
            min(cap.speed_rad_s, max(-cap.speed_rad_s, speed)),
        )
