"""Pacing for archived inputs. Never adjust real timestamps or system time."""

from __future__ import annotations

import time
from collections.abc import Callable

TAIL = 8_000_000
NS = 1_000_000_000


def raw() -> int:
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


def interval(remaining: int) -> int:
    """Keep 1/8 of a long delay in reserve before rereading the raw clock."""
    if remaining <= 0:
        return 0
    return (remaining * 7) // 8 if remaining > TAIL else remaining


def release(
    due: int,
    *,
    guard: bool = True,
    now: Callable[[], int] = raw,
    wait: Callable[[float], None] = time.sleep,
    adjusted: Callable[[], int] = time.monotonic_ns,
    log: list[tuple[int, int, int, int]] | None = None,
) -> int:
    current = now()
    while current < due:
        left = due - current
        requested = interval(left) if guard else left
        before = adjusted()
        wait(requested / NS)
        elapsed = adjusted() - before
        future = now()
        if future < current or elapsed < 0:
            raise RuntimeError("nonmonotonic time source")
        if log is not None:
            log.append((left, requested, future - current, elapsed))
        current = future
    return current - due
