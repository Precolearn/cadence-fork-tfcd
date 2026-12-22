"""Bounded coordinates, tactile fields, and a read-only stroke inspector."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from .certificates import Array
from .mesh import Mesh, Point, neighbors

BLANK: Point = (0.0, 0.0, 0.0, 0.0)


def trace(
    line: Sequence[Sequence[int]], side: int, *, width: int = 256, height: int = 256, top: int = 64
) -> list[tuple[int, Point]]:
    """Only the present point, its predecessor and the running count are used."""
    if not 2 <= len(line) <= 256:
        raise ValueError("expected 2-256 points")
    prev_x, prev_y = 0, 0
    events: list[tuple[int, Point]] = []
    for k, p in enumerate(line):
        if not isinstance(p, (list, tuple)) or len(p) != 2 or any(type(i) is not int for i in p):
            raise ValueError("integer coordinates required")
        x, y = p
        if not 0 <= x < width or not top <= y < top + height:
            raise ValueError("out of frame")
        idx = ((y - top) * side // height) * side + x * side // width
        dx, dy = (x - prev_x, y - prev_y) if k else (0, 0)
        norm = max(1.0, math.hypot(dx, dy))
        events.append((idx, (2.0, 1 + dx / norm, 1 + dy / norm, 4 * (k + 1) / (k + 33))))
        prev_x, prev_y = x, y
    return events


def _cross(gates: bytearray, side: int, last: int, cell: int) -> bool:
    for k, delta in enumerate((-1, 1, -side, side)):
        if (
            cell - last == delta
            and (k >= 2 or last // side == cell // side)
            and not gates[last] & (1 << k)
        ):
            gates[last] |= 1 << k
            gates[cell] |= 1 << (k ^ 1)
            return True
    return False


def connections(side: int, lessons: Iterable[Sequence[tuple[int, Point]]]) -> bytes:
    """No class names. Only a cardinal crossing of two cells creates a reciprocal edge."""
    allowed = neighbors(side)
    out = bytearray(len(allowed))
    for path in lessons:
        last = -1
        for i, _ in path:
            if type(i) is not int or not 0 <= i < len(out):
                raise ValueError("cell outside frame")
            if last >= 0:
                _cross(out, side, last, i)
            last = i
    return bytes(out)


def pooled(values: Array, side: int) -> Array:
    """Retain the founder identity in each 8 x 8 spatial bin."""
    if (
        side not in (16, 32, 64)
        or values.ndim != 2
        or values.shape[0] != side * side
        or values.shape[1] not in (2, 4)
    ):
        raise ValueError("unexpected field")
    width = side // 16
    counts = values.reshape(8, width, 2, 8, width, 2, -1).sum(axis=(1, 4)).ravel()
    scale = float(np.linalg.norm(counts))
    if not math.isfinite(scale) or scale <= 1e-14:
        raise ValueError("empty or invalid field")
    return np.asarray(counts / scale, dtype=np.float64)


def inspect_ink(line: object, mode: str) -> dict[str, Any]:
    """No persistent changes, labels, commands or connection to the live simulator."""
    if mode not in ("full", "trace", "none") or type(line) is not list:
        raise ValueError("invalid inspection")
    side = 32
    events = trace(line, side, width=481, height=217, top=0)
    masks = None if mode == "full" else bytes(side * side)
    grid = Mesh(side, links=masks)
    frames = []
    motor = grid.motors()
    update_count = swept = 0
    gates = bytearray(grid.links)
    gate_count = sum(x.bit_count() for x in gates)
    for t, (cell, inputs) in enumerate(events):
        links: dict[int, int] = {}
        if mode == "trace" and t:
            last = events[t - 1][0]
            if _cross(gates, side, last, cell):
                links = {last: gates[last], cell: gates[cell]}
                gate_count += 2
        work = grid.step({cell: inputs}, links)
        update_count += work.evaluations
        swept += work.rounds * side**2
        current = grid.motors()
        difference = np.linalg.norm(current - motor, axis=1)
        changed = np.flatnonzero(difference > 0)
        frames.append(
            dict(
                cell=cell,
                edges=gate_count,
                peak=work.peak,
                rounds=work.rounds,
                local=work.evaluations,
                total=update_count,
                full=swept,
                activity=[[int(j), round(float(difference[j]), 12)] for j in changed],
            )
        )
        motor = current
    return dict(side=side, mode=mode, frames=frames, residual=grid.residual(), physical_authority=False)
