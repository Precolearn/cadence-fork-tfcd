"""Two independent diagnostics. Neither a frozen observation nor a guessed label can issue an action."""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Pair:
    tick: int
    shared: int | None
    local: int
    margin: int

    @property
    def use_shared(self):
        return self.shared is not None and self.margin > 0

    @property
    def action(self):
        return self.shared if self.use_shared else self.local


class Recent:
    """Limited to paired, binary and action-independent observations."""

    def __init__(self):
        self.gains = deque(maxlen=3)
        self.tick = 0
        self.active = None

    def decide(self, tick, shared, local):
        if self.active is not None:
            raise RuntimeError("awaiting feedback")
        if type(tick) is not int or tick != self.tick:
            raise ValueError("out-of-order decision")
        for v in (local,) if shared is None else (shared, local):
            if type(v) is not int or v not in (0, 1):
                raise ValueError("binary actions only")
        self.active = Pair(tick, shared, local, sum(self.gains) if shared is not None else 0)
        return self.active

    def settle(self, choice, success):
        if self.active is None or choice is not self.active:
            raise ValueError("wrong or duplicate response")
        if success is not None and type(success) is not bool:
            raise ValueError("invalid outcome")
        if success is None or choice.shared is None:
            self.gains.clear()
        else:
            vote = choice.action ^ int(not success)
            self.gains.append(int(vote == choice.shared) - int(vote == choice.local))
        self.active = None
        self.tick += 1


def observe_history(x, reported, warm):
    """A read-only individual reference after warm-up. Alarm at t includes observations only through t-1."""
    x = np.asarray(x, dtype=np.float64)
    reported = np.asarray(reported)
    if (
        x.ndim != 2
        or reported.shape != (len(x),)
        or type(warm) is not int
        or not 1 <= warm <= min(24, len(x))
    ):
        raise ValueError("invalid reference length")
    if reported.dtype.kind not in "biu" or not np.isin(reported, (0, 1)).all():
        raise ValueError("complete binary history required")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("invalid reference features")
    unit = x / norms
    # Only the prefix columns are visible, even during the opposite rule.
    match = (unit[warm:] @ unit[:warm].T).argmax(axis=1)
    reference = np.zeros(len(x), dtype=int)
    reference[warm:] = reported[:warm][match]
    alarm = np.zeros(len(x), dtype=int)
    risk = 0
    for i in range(warm, len(x) - 1):
        risk = max(0, min(4, risk + (1 if reported[i] != reference[i] else -1)))
        alarm[i + 1] = int(risk == 4 or (risk != 0 and alarm[i]))
    return reference, alarm


def route(candidates, local, forced, reported):
    """Score both voices on the same observations. The frozen diagnostic never enters this function."""
    policy = Recent()
    trace = {n: [] for n in ("gate", "use", "lag1", "lag2", "lag4", "lag5", "recent", "discount")}
    recent = deque(maxlen=8)
    discounted = 0.0
    for i, (c, h, f, z) in enumerate(zip(candidates, local, forced, reported, strict=True)):
        if type(f) not in (int, bool) or f not in (0, 1):
            raise ValueError("invalid fallback flag")
        choice = policy.decide(i, None if f else c, h)
        trace["gate"].append(choice.action)
        trace["use"].append(int(choice.use_shared))
        for n in (1, 2, 4, 5, 8):
            key = "recent" if n == 8 else f"lag{n}"
            trace[key].append(c if not f and sum(list(recent)[-n:]) > 0 else h)
        trace["discount"].append(c if not f and discounted > 0 else h)
        if z is not None:
            if not isinstance(z, (int, np.integer, np.bool_)) or z not in (0, 1):
                raise ValueError("invalid reported answer")
            z = int(z)
        policy.settle(choice, None if z is None else choice.action == z)
        if f or z is None:
            recent.clear()
            discounted = 0.0
        else:
            gain = int(z == c) - int(z == h)
            recent.append(gain)
            discounted = 0.875 * discounted + gain
    return trace
