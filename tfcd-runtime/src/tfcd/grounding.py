"""Learn names from one accelerometer and transfer by simultaneous observations only."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .activity import WIDTH, compiled, features
from .certificates import Array

SENSORS = {"torso": "軀幹", "arm": "右臂", "leg": "右腿"}
ANCHORS = 96
NAMES = 19
LENGTH = 125
ASSETS = Path(__file__).with_name("data")
WEIGHTS = "cc87a82e40932bb5f72f88eb6b15a49020968d48dc34916b68a247c12cb18981"
CLIPS = "455451f9a2e0e0b5ead4afe9134a25b6aa900904ad956fb47edbcdacf0cc38fd"
LIMIT = 0.15


def describe(window: Array, *, native: bool = False) -> Array:
    """Five seconds at 25 Hz. The padding holds the endpoint for three FFT samples."""
    a = np.asarray(window, dtype=np.float64)
    if a.shape != (LENGTH, 3) or not np.all(np.abs(a) <= 156):
        raise ValueError("expected 125 finite raw triaxial accelerations")
    v = np.pad(a / 9.80665, ((0, 3), (0, 0)), mode="edge")
    return compiled(v)[0] if native else features(v)


def _checked(a: Array, shape: tuple[int, ...]) -> Array:
    if a.shape != shape or not np.all(np.abs(a) < 1e9):
        raise ValueError("invalid array")
    return np.frombuffer(a.astype("<f4").tobytes(), dtype="<f4").reshape(shape).astype(np.float64)


@dataclass(frozen=True, slots=True)
class Reference:
    center: Array
    scale: Array
    landmarks: Array

    @classmethod
    def capture(cls, x: Array, count: int = ANCHORS) -> Reference:
        if (
            type(count) is not int
            or count not in (0, ANCHORS)
            or not count <= len(x) <= 20000
            or x.shape != (len(x), WIDTH)
            or not len(x)
        ):
            raise ValueError("invalid anchor set")
        mean = x.mean(axis=0)
        std = np.maximum(x.std(axis=0), 1e-4)
        mean[0], std[0] = 0.0, 1.0
        center, scale = _checked(mean, (WIDTH,)), _checked(std, (WIDTH,))
        # The caller shuffles the calibration windows before the first one arrives.
        points = np.clip((x[:count] - center) / scale, -6, 6)
        return cls(center, scale, _checked(points, (count, WIDTH)))

    def transform(self, x: Array) -> Array:
        if (
            not 1 <= len(x) <= 20000
            or x.shape != (len(x), WIDTH)
            or not np.all(x[:, 0] == 1)
            or not np.isfinite(x).all()
        ):
            raise ValueError("invalid sensor features")
        z = np.clip((x - self.center) / self.scale, -6, 6)
        if not len(self.landmarks):
            return np.asarray(z, dtype=np.float64)
        # Anchor order is retained. Avoid a [window, anchor, feature] tensor.
        norm = np.sum(z * z, axis=1, keepdims=True)
        a = self.landmarks
        dist = np.maximum(0, norm + np.sum(a * a, axis=1) - 2 * z @ a.T)
        relative = 4 * np.exp(-dist / WIDTH)
        return np.column_stack((z, relative))


class Witness:
    """Mergeable sufficient statistics with a fixed input space. No raw signal buffer."""

    def __init__(self, reference: Reference):
        self.reference = reference
        d = WIDTH + len(reference.landmarks)
        self.gram = np.zeros((d, d))
        self.cross = np.zeros((d, NAMES))
        self.seen = 0

    def observe(self, x: Array, answers: Array) -> None:
        if (
            answers.shape != (len(x), NAMES)
            or not np.all(abs(answers) < 1e6)
            or self.seen + len(x) > 2**32
        ):
            raise ValueError("invalid teacher")
        design = self.reference.transform(x)
        self.gram += design.T @ design
        self.cross += design.T @ answers
        self.seen += len(x)

    def consolidate(self) -> Association:
        if not self.seen:
            raise ValueError("no experience")
        penalty = np.full(len(self.gram), self.seen * 0.001)
        penalty[0] = 0.0
        weights = np.linalg.solve(self.gram + np.diag(penalty), self.cross)
        return Association(self.reference, _checked(weights, self.cross.shape))


@dataclass(frozen=True, slots=True)
class Association:
    basis: Reference
    weights: Array

    def scores(self, x: Array) -> Array:
        result = self.basis.transform(x) @ self.weights
        if not np.isfinite(result).all():
            raise ValueError("invalid prediction")
        return np.asarray(result, dtype=np.float64)

    def pack(self) -> bytes:
        arrays = (self.basis.center, self.basis.scale, self.basis.landmarks, self.weights)
        return b"".join(t.astype("<f4").tobytes() for t in arrays)


def teach(x: Array, words: list[str]) -> tuple[tuple[str, ...], Association]:
    if len(words) != len(x) or any(not isinstance(w, str) or not 1 <= len(w) <= 24 for w in words):
        raise ValueError("invalid demonstrations")
    names = tuple(dict.fromkeys(words))
    if len(names) != NAMES:
        raise ValueError("expected all names")
    mapping = {w: j for j, w in enumerate(names)}
    channel = Witness(Reference.capture(x))
    for i in range(0, len(x), 64):
        targets = np.eye(NAMES)[[mapping[w] for w in words[i : i + 64]]]
        channel.observe(x[i : i + 64], targets)
    return names, channel.consolidate()


def transfer(
    teacher: Association, source: Array, target: Array, *, landmarks: bool = True
) -> Association:
    """Only the two parallel sequences are supplied. No names, subject or activity IDs."""
    if source.shape != target.shape or type(landmarks) is not bool:
        raise ValueError("incomplete pair sequence")
    channel = Witness(Reference.capture(target, ANCHORS if landmarks else 0))
    for i in range(0, len(target), 64):
        channel.observe(target[i : i + 64], teacher.scores(source[i : i + 64]))
    return channel.consolidate()


@dataclass(frozen=True, slots=True)
class Grounded:
    words: tuple[str, ...]
    readers: dict[str, Association]

    def pack(self) -> bytes:
        lexicon = json.dumps(self.words, ensure_ascii=False, separators=(",", ":")).encode()
        if len(lexicon) > 2048 or set(self.readers) != set(SENSORS):
            raise ValueError("incomplete memory")
        body = (
            b"TCWORD01"
            + struct.pack("<H", len(lexicon))
            + lexicon
            + b"".join(self.readers[k].pack() for k in SENSORS)
        )
        return body + hashlib.sha256(body).digest()

    @classmethod
    def restore(cls, raw: bytes) -> Grounded:
        if (
            not isinstance(raw, bytes)
            or not 42 < len(raw) < 160000
            or raw[:8] != b"TCWORD01"
            or hashlib.sha256(raw[:-32]).digest() != raw[-32:]
        ):
            raise ValueError("invalid word memory")
        end = 10 + struct.unpack_from("<H", raw, 8)[0]
        if end > 2058:
            raise ValueError("vocabulary size")
        names = json.loads(raw[10:end])
        if (
            not isinstance(names, list)
            or len(names) != NAMES
            or any(not isinstance(w, str) or not 1 <= len(w) <= 24 for w in names)
            or len(set(names)) != NAMES
        ):
            raise ValueError("invalid vocabulary")
        blocks = np.frombuffer(raw[end:-32], "<f4").reshape(3, -1)
        channels = {}
        for name, row in zip(SENSORS, blocks, strict=True):
            stop = (2 + ANCHORS) * WIDTH
            if not np.all(np.abs(row) < 1e9) or not np.all(row[WIDTH : 2 * WIDTH] > 0):
                raise ValueError("invalid anchor parameters")
            basis = Reference(
                row[:WIDTH], row[WIDTH : 2 * WIDTH], row[2 * WIDTH : stop].reshape(ANCHORS, WIDTH)
            )
            # Match float64 accumulation used by the training reader, down to the landmark norms.
            basis = Reference(
                *(a.astype(np.float64) for a in (basis.center, basis.scale, basis.landmarks))
            )
            channel = Association(basis, row[stop:].astype(np.float64).reshape(WIDTH + ANCHORS, NAMES))
            for v in (basis.center, basis.scale, basis.landmarks, channel.weights):
                v.setflags(write=False)
            channels[name] = channel
        result = cls(tuple(names), channels)
        if result.pack() != raw:
            raise ValueError("noncanonical word memory")
        return result

    def name(self, channel: str, window: Array, *, native: bool = False) -> dict[str, Any]:
        if channel not in self.readers:
            raise ValueError("unknown sensor")
        scores = self.readers[channel].scores(describe(window, native=native)[None, :])[0]
        return self._answer(channel, scores)

    def consult(self, windows: Array, *, full: bool = False, native: bool = False) -> dict[str, Any]:
        """Stop computing feature vectors after a sufficient score gap. No acquisition is implied."""
        if (
            type(full) is not bool
            or windows.shape != (3, LENGTH, 3)
            or not np.all(np.abs(windows) <= 156)
        ):
            raise ValueError("three synchronous channels required")
        combined = np.zeros(NAMES)
        used = []
        for k, window in zip(SENSORS, windows, strict=True):
            used.append(k)
            combined += self.readers[k].scores(describe(window, native=native)[None, :])[0]
            answer = self._answer("full" if full else "auto", combined / len(used))
            if not full and answer["word"] is not None:
                break
        return {**answer, "used": used}

    def _answer(self, channel: str, scores: Array) -> dict[str, Any]:
        i, j = map(int, np.argsort(-scores, kind="stable")[:2])
        gap = float(scores[i] - scores[j])
        return dict(
            sensor=channel,
            body=SENSORS.get(channel, "三處平均" if channel == "full" else "依分差追加"),
            word=self.words[i] if gap >= LIMIT else None,
            first=self.words[i],
            second=self.words[j],
            gap=gap,
            minimum_gap=LIMIT,
            physical_authority=False,
        )


def _data(name: str, expected: str) -> bytes:
    path = ASSETS / name
    if path.stat().st_size > 160000:
        raise ValueError("asset quota")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("unverified demonstration")
    return data


@lru_cache(maxsize=1)
def packaged() -> Grounded:
    return Grounded.restore(_data("words.bin", WEIGHTS))


def clips() -> tuple[Array, list[str]]:
    raw = _data("clips.bin", CLIPS)
    ids = raw[:NAMES]
    if sorted(ids) != list(range(NAMES)):
        raise ValueError("missing demo reference")
    x = np.frombuffer(raw[NAMES:], "<i2").reshape(NAMES, 3, LENGTH, 3)
    return x.astype(np.float64) / 128.0, [packaged().words[i] for i in ids]


def demonstrate(index: int, *, native: bool = False) -> dict[str, Any]:
    if type(index) is not int or not 1 <= index <= NAMES:
        raise ValueError("unknown segment")
    signals, answers = clips()
    reader = packaged()
    rows = [
        reader.name(k, window, native=native)
        for k, window in zip(SENSORS, signals[index - 1], strict=True)
    ]
    return dict(
        segment=index,
        rows=rows,
        adaptive=reader.consult(signals[index - 1], native=native),
        full=reader.consult(signals[index - 1], full=True, native=native),
        reference=answers[index - 1],
        subject=7,
        model=WEIGHTS,
        source="UCI DSADS",
        physical_authority=False,
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    p.add_argument("--native", action="store_true", help="use native features with a reference fallback")
    group.add_argument("--demo", type=int, choices=range(1, NAMES + 1))
    group.add_argument(
        "--sensor",
        choices=[*SENSORS, "auto", "full"],
        help="125 triples per line. For auto or full send three arrays (torso, arm, leg)",
    )
    args = p.parse_args()
    if args.demo is not None:
        print(json.dumps(demonstrate(args.demo, native=args.native), ensure_ascii=False))
        return 0
    while line := sys.stdin.readline(32769):
        if len(line) > 32768:
            raise ValueError("input quota")
        row = json.loads(line)
        joint = args.sensor in ("auto", "full")
        series = row if joint else [row]
        if (
            not isinstance(series, list)
            or len(series) != (3 if joint else 1)
            or any(
                not isinstance(part, list)
                or len(part) != LENGTH
                or any(
                    not isinstance(v, list) or len(v) != 3 or any(type(n) not in (float, int) for n in v)
                    for v in part
                )
                for part in series
            )
        ):
            raise ValueError("expected 125 accelerometer triples")
        observation = np.asarray(row, dtype=np.float64)
        result = (
            packaged().consult(observation, full=args.sensor == "full", native=args.native)
            if joint
            else packaged().name(args.sensor, observation, native=args.native)
        )
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
