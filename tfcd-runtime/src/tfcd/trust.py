"""Feedback strictly after each forecast horizon. Bounded state, no physical output."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from collections import deque
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TextIO

import numpy as np

from .dynamics import HISTORY, HORIZONS, MAX_SIGNAL, Predictor, learn
from .journal import initialize, journal

DECAY = 255 / 256
HEADER = struct.Struct("<4sQIdddHH")
LIMIT = 1 << 48
MAX_TRAIN = 250000
MAX_WARM = 1 << 20
MAX_FORECAST = 1e20


@dataclass(frozen=True, slots=True)
class Forecast:
    target: int
    estimate: float
    output_only: float
    live: float
    weight: float
    settled: int


class Trust:
    """Mix a trained candidate with an output-only alternative. All pairs are in observation units."""

    def __init__(self, output: Predictor, live: Predictor, *, warm: int = HISTORY, decay: float = DECAY):
        if (
            output.kind != "output"
            or live.kind == "plan"
            or live.horizon != output.horizon
            or live.count != output.count
        ):
            raise ValueError("expected two comparable, causal predictors")
        if (
            type(warm) is not int
            or not HISTORY <= warm <= MAX_WARM
            or type(decay) is not float
            or decay not in (DECAY, 1.0)
        ):
            raise ValueError("unsupported initialisation or discount")
        self.output = output
        self.live = live
        self.warm = warm
        self.decay = decay
        self.tick = 0
        self._history: deque[tuple[float, float]] = deque(maxlen=HISTORY)
        self._pending: deque[tuple[float, float]] = deque(maxlen=live.horizon)
        self._c = 0.0
        self._v = 0.0

    @property
    def settled(self) -> int:
        return max(0, self.tick + 1 - self.warm - self.live.horizon)

    @property
    def weight(self) -> float:
        return min(1.0, max(0.0, self._c / self._v)) if self._v else 1.0

    def observe(self, tick: int, u: float, y: float) -> Forecast | None:
        if type(tick) is not int or tick != self.tick or not 0 <= tick < LIMIT - 1:
            raise ValueError(f"expected sequential time {self.tick}")
        if not all(math.isfinite(v) and abs(v) <= MAX_SIGNAL for v in (u, y)):
            raise ValueError("invalid reading")
        frame = (float(u), float(y))
        if self.tick + 1 < self.warm:
            self._history.append(frame)
            self.tick += 1
            return None
        # Construct and check predictions before advancing any mutable state.
        past = np.asarray([*self._history, frame][-HISTORY:], dtype=np.float64)[None, ...]
        b = float(self.output.predict(past)[0])
        candidate = float(self.live.predict(past)[0])
        if max(abs(b), abs(candidate)) > MAX_FORECAST:
            raise ArithmeticError("forecast outside numerical bounds")
        if len(self._pending) == self.live.horizon:
            old, other = self._pending.popleft()
            d = other - old
            self._c = self.decay * self._c + d * (frame[1] - old)
            self._v = self.decay * self._v + d * d
        self._pending.append((b, candidate))
        self._history.append(frame)
        self.tick += 1
        a = self.weight
        return Forecast(tick + self.live.horizon, b + a * (candidate - b), b, candidate, a, self.settled)

    def pack(self) -> bytes:
        p, q = self.output.pack(), self.live.pack()
        raw = HEADER.pack(b"TR01", self.tick, self.warm, self.decay, self._c, self._v, len(p), len(q))
        raw += p + q + np.asarray([*self._history, *self._pending], dtype="<f8").tobytes()
        return hashlib.sha256(raw).digest() + raw

    @classmethod
    def unpack(cls, data: bytes) -> Trust:
        raw = data[32:]
        if len(raw) < HEADER.size or hashlib.sha256(raw).digest() != data[:32]:
            raise ValueError("damaged forecast state")
        v, t, w, r, c, s, p, q = HEADER.unpack_from(raw)
        if (
            v != b"TR01"
            or t >= LIMIT
            or not math.isfinite(c)
            or abs(c) > 1e58
            or not math.isfinite(s)
            or not 0.0 <= s <= 1e58
        ):
            raise ValueError("invalid accumulator")
        a = HEADER.size
        out = cls(
            Predictor.unpack(raw[a : a + p]), Predictor.unpack(raw[a + p : a + p + q]), warm=w, decay=r
        )
        n = min(t, HISTORY)
        m = min(max(0, t - w + 1), out.live.horizon)
        if len(raw) != a + p + q + 16 * (n + m):
            raise ValueError("wrong queue length")
        pairs = np.frombuffer(raw[a + p + q :], dtype="<f8").reshape((n + m, 2))
        if not (
            np.isfinite(pairs).all()
            and (np.abs(pairs[:n]) <= MAX_SIGNAL).all()
            and (np.abs(pairs[n:]) <= MAX_FORECAST).all()
        ):
            raise ValueError("bad stored reading")
        out.tick = t
        if out.settled == 0 and (c or s):
            raise ValueError("feedback without an outcome")
        out._c, out._v = c, s
        for x, y in pairs[:n]:
            out._history.append((float(x), float(y)))
        for b, candidate in pairs[n:]:
            out._pending.append((float(b), float(candidate)))
        return out


def samples(source: TextIO) -> Iterator[tuple[int, float, float]]:
    """Strict, headerless rows: zero-based integer time, known input, measured output."""
    while line := source.readline(257):
        parts = line.strip().split(",")
        if len(line) > 256 or len(parts) != 3 or not parts[0].isascii() or not parts[0].isdecimal():
            raise ValueError("expected tick,u,y with at most 256 characters")
        tick = int(parts[0])
        u, y = float(parts[1]), float(parts[2])
        if not all(math.isfinite(z) and abs(z) <= MAX_SIGNAL for z in (u, y)):
            raise ValueError("invalid reading")
        yield tick, u, y


def create(root: Path, source: TextIO, h: int, warm: int) -> dict[str, int | str]:
    rows: list[tuple[float, float]] = []
    for t, u, y in samples(source):
        if t != len(rows) or t >= MAX_TRAIN:
            raise ValueError("nonsequential or excessive fitting data")
        rows.append((u, y))
    models = learn(np.asarray(rows, dtype=np.float64), h).models
    unit = Trust(models["output"], models["live"], warm=warm)
    initialize(root)
    with journal(root) as disk:
        receipt = disk.publish(1, unit.pack())
    return dict(
        fit=len(rows), horizon=h, chosen=unit.live.kind, warm=warm, next_tick=0, receipt=receipt.digest
    )


def follow(root: Path, source: TextIO, output: TextIO, checkpoint: int = 256) -> None:
    if type(checkpoint) is not int or not 1 <= checkpoint <= 4096:
        raise ValueError("checkpoint interval must be 1 to 4096")
    with journal(root, min_generation=1) as disk:
        state = Trust.unpack(disk.current.data)
        if disk.current.tick != state.tick + 1:
            raise ValueError("inconsistent time")
        for tick, u, y in samples(source):
            guess = state.observe(tick, u, y)
            if state.tick % checkpoint == 0:
                disk.publish(state.tick + 1, state.pack())
            print(
                json.dumps(
                    dict(
                        tick=tick,
                        forecast=asdict(guess) if guess else None,
                        saved_through=disk.current.tick - 2,
                    ),
                    allow_nan=False,
                ),
                file=output,
                flush=True,
            )
        if disk.current.tick < state.tick + 1:
            disk.publish(state.tick + 1, state.pack())
        print(
            json.dumps(dict(next_tick=state.tick, settled=state.settled, receipt=disk.current.digest)),
            file=output,
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local forecasts only. Read headerless tick,u,y from stdin."
    )
    parser.add_argument("memory", type=Path)
    command = parser.add_subparsers(dest="mode", required=True)
    train = command.add_parser("train")
    train.add_argument("--horizon", type=int, choices=HORIZONS, required=True)
    train.add_argument("--warm", type=int, default=HISTORY)
    stream = command.add_parser("follow")
    stream.add_argument("--checkpoint", type=int, default=256)
    command.add_parser("status")
    args = parser.parse_args()
    try:
        if args.mode == "train":
            print(json.dumps(create(args.memory, sys.stdin, args.horizon, args.warm), allow_nan=False))
        elif args.mode == "follow":
            follow(args.memory, sys.stdin, sys.stdout, args.checkpoint)
        else:
            with journal(args.memory, min_generation=1) as disk:
                state = Trust.unpack(disk.current.data)
                if disk.current.tick != state.tick + 1:
                    raise ValueError("inconsistent time")
                print(
                    json.dumps(
                        dict(
                            next_tick=state.tick,
                            settled=state.settled,
                            weight=state.weight,
                            chosen=state.live.kind,
                            horizon=state.live.horizon,
                            receipt=disk.current.digest,
                        ),
                        allow_nan=False,
                    )
                )
    except (ValueError, ArithmeticError, OSError, RuntimeError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
