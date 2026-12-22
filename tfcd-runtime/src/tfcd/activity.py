"""Three-axis activity prototypes via online sufficient statistics, with no raw log."""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import sys
from collections.abc import Iterator
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .certificates import Array
from .journal import initialize, journal
from .percepts import Percepts

LABELS = ("步行", "上樓", "下樓", "坐姿", "站姿", "躺姿")
SAMPLES = 128
WIDTH = 1 + 4 * 19 + 3
MODEL = Path(__file__).with_name("data") / "activity.bin"
SHA256 = "47f9de1c125b72432b08443dbcafb72ee4272d85ffa140e0b9b28dab880dfae0"
POCKET_SHA256 = "abaedf956dd04feb58c0ccb05c0e8f6d31f62cfaff2b1c966f9958c6f02037ce"
PROFILES = {"waist": LABELS, "pocket": (*LABELS[:-1], "慢跑")}


def features(window: Array) -> Array:
    x = np.asarray(window, dtype=np.float64)
    if x.shape != (128, 3) or not np.all(np.abs(x) <= 16):
        raise ValueError("expected 128 three-axis readings in g")
    x = np.column_stack((x, np.linalg.norm(x, axis=1)))
    centered = x - x.mean(axis=0)
    spread = x.std(axis=0)
    vel = np.diff(x, axis=0)
    spec = np.abs(np.fft.rfft(centered, axis=0)[1:]) / 64.0
    unit = centered / np.maximum(spread, 0.0001)
    corr = unit.T @ unit / 128
    return np.concatenate(
        (
            [1.0],
            x.mean(axis=0),
            spread,
            np.log(spread + 0.001),
            np.abs(vel).mean(axis=0),
            vel.std(axis=0),
            np.abs(centered).mean(axis=0),
            centered.min(axis=0),
            centered.max(axis=0),
            (unit**3).mean(axis=0),
            (unit**4).mean(axis=0) / 10.0,
            spec.argmax(axis=0) / 64.0,
            *(
                np.log(0.001 + np.linalg.norm(spec[a:b], axis=0))
                for a, b in ((0, 2), (2, 4), (4, 6), (6, 9), (9, 13), (13, 20), (20, 32), (32, 64))
            ),
            corr[np.triu_indices(3, k=1)],
        )
    )


@lru_cache(maxsize=1)
def _reader() -> ct.CDLL:
    d = ct.CDLL(str(MODEL.parent.parent / "libtfcd_signal.so"))
    d.tfcd_signal_128.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
    d.tfcd_signal_128.restype = ct.c_int
    return d


def compiled(window: Array) -> tuple[Array, bool]:
    """Same feature contract. A near-tied spectral maximum uses reference peak ordering."""
    v = np.require(window, dtype=np.float64, requirements=["C", "A"])
    if v.shape != (SAMPLES, 3):
        raise ValueError("expected 128 triples")
    out = np.empty(WIDTH, dtype=np.float64)
    status = _reader().tfcd_signal_128(v.ctypes.data, SAMPLES, out.ctypes.data, WIDTH)
    if status == 1:
        return features(v), True
    if status != 0:
        raise ValueError("invalid acceleration")
    return out, False


class ActivityLearner:
    """One labeled window at a time. Fixed storage independent of the number seen."""

    def __init__(self) -> None:
        self.gram = np.zeros((WIDTH, WIDTH))
        self.sums = np.zeros((WIDTH, len(LABELS)))
        self.seen = 0

    def teach(self, x: Array, label: int) -> None:
        if type(label) is not int or not 0 <= label < len(LABELS):
            raise ValueError("unknown activity")
        if self.seen >= 2**40:
            raise OverflowError("activity lifetime")
        row = features(x)
        self.gram += np.outer(row, row)
        self.sums[:, label] += row
        self.seen += 1

    def consolidate(self) -> Array:
        if not np.all(self.sums[0] > 0):
            raise ValueError("missing activity demonstrations")
        ridge = np.diag(np.maximum(np.diag(self.gram), 1.0) * 1e-4)
        return np.asarray(np.linalg.solve(self.gram + ridge, self.sums), dtype=np.float64)


def read_weights(profile: str = "waist") -> Array:
    if profile not in PROFILES:
        raise ValueError("unknown profile")
    source, expected = (
        (MODEL, SHA256) if profile == "waist" else (MODEL.with_name("pocket.bin"), POCKET_SHA256)
    )
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("activity weights changed")
    return np.frombuffer(data, dtype="<f8").reshape(WIDTH, len(LABELS))


class WindowReader:
    """Optional bounded reuse for very still windows, measured against the same full readout."""

    def __init__(self, weights: Array, adaptive: bool = False, *, native: bool = False):
        if weights.shape != (WIDTH, 6) or not np.all(np.isfinite(weights)) or type(adaptive) is not bool:
            raise ValueError("bad activity model")
        if type(native) is not bool:
            raise ValueError("choose a feature engine")
        self.native = native
        self.weights = weights
        self.adaptive = adaptive
        self.anchor: Array | None = None
        self.age = 0
        self.index = -1
        self.margin = 0.0

    def reset(self) -> None:
        self.anchor = None
        self.age = 0

    def classify(self, window: Array) -> int:
        if (
            self.adaptive
            and self.anchor is not None
            and self.age < 3
            and window.shape == (128, 3)
            and np.all(np.abs(window - self.anchor) <= 0.05)
            and np.all(np.abs(window) <= 16)
        ):
            self.age += 1
            return self.index
        scores = (compiled(window)[0] if self.native else features(window)) @ self.weights
        self.index = int(np.argmax(scores))
        self.margin = float(np.subtract(*np.sort(scores)[-1:-3:-1]))
        self.reset()
        if self.adaptive and self.index in (3, 4) and self.margin >= 0.15:
            self.anchor = window.mean(axis=0)
        return self.index


class Activity:
    """Passive three-axis 50 Hz input. The placement is supplied explicitly."""

    def __init__(self, profile: str = "waist", *, adaptive: bool = False, native: bool = False) -> None:
        self._buf = np.zeros((SAMPLES, 3))
        self._last = -1
        self._seen = 0
        self._reader = WindowReader(read_weights(profile), adaptive, native=native)
        self.profile = profile
        self._stream = 0

    def observe(self, g: Array, stamp_ns: int) -> dict[str, object] | None:
        x = np.asarray(g, dtype=np.float64)
        if (
            x.shape != (3,)
            or not np.all(np.abs(x) <= 16)
            or type(stamp_ns) is not int
            or stamp_ns <= self._last
            or stamp_ns >= 1 << 63
        ):
            raise ValueError("invalid time or acceleration")
        if self._last >= 0 and not 15_000_000 <= stamp_ns - self._last <= 25_000_000:
            self._seen = 0
            self._stream += 1
            self._reader.reset()
        self._last = stamp_ns
        self._buf[self._seen % 128] = x
        self._seen += 1
        if self._seen < 128 or self._seen % 64:
            return None
        order = (np.arange(128) + self._seen) % 128
        idx = self._reader.classify(self._buf[order])
        return {
            "stamp_ns": stamp_ns,
            "profile": self.profile,
            "stream": self._stream,
            "activity": PROFILES[self.profile][idx],
            "margin": self._reader.margin,
            "reused_windows": self._reader.age,
            "physical_authority": False,
        }


def excerpts() -> Array:
    data = MODEL.with_name("replay.bin").read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "b84540dd2ee7ab5d5e6f681bf78af6c609f686d0346a48c7a9ac974debae83f6"
    ):
        raise ValueError("activity demo changed")
    return np.asarray(np.frombuffer(data, "<i2").reshape(6, 320, 3) / 4096.0, dtype=np.float64)


def samples() -> Iterator[tuple[Array, int]]:
    while line := sys.stdin.readline(2049):
        if len(line) > 2048:
            raise ValueError("oversized sample")
        item = json.loads(line)
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("g"), list)
            or len(item["g"]) != 3
            or any(type(n) not in (float, int) for n in item["g"])
            or type(item.get("stamp_ns")) is not int
        ):
            raise ValueError("expected g and stamp_ns")
        yield np.asarray(item["g"], dtype=np.float64), item["stamp_ns"]


def demo(agent: Activity, book: Percepts) -> Iterator[dict[str, Any]]:
    if agent.profile != "waist":
        raise ValueError("UCI clip requires the waist profile")
    if book.windows and book.origin != "uci-demo":
        raise ValueError("do not mix recorded signals and demonstration clips")
    book.origin = "uci-demo"
    for i, clip in enumerate(excerpts()):
        for j, x in enumerate(clip):
            # A gap discards the previous ring and prevents transitions between clips.
            prediction = agent.observe(x, (400 * i + j) * 20_000_000)
            if prediction is not None:
                book.feed(prediction)
                yield {**prediction, "reference": LABELS[i], "clip": i + 1}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=tuple(PROFILES), default="waist")
    p.add_argument("--adaptive", action="store_true", help="opt in to bounded reuse for still samples")
    p.add_argument("--native", action="store_true", help="fixed 128-point native feature engine")
    p.add_argument("--store", type=Path, help="private POSIX directory, summary data only")
    p.add_argument("--demo", action="store_true", help="replay six UCI clips offline")
    p.add_argument("--ask", action="append", default=[])
    args = p.parse_args()
    if args.ask and not args.store and not args.demo:
        p.error("specify --store or --demo")
    if args.demo and args.profile != "waist":
        p.error("UCI clips use --profile waist")
    if args.store and not args.store.exists():
        if args.ask and not args.demo:
            p.error("no recorded observations")
        args.store.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        initialize(args.store)

    def emit(item: dict[str, Any]) -> None:
        print(json.dumps(item, ensure_ascii=False, allow_nan=False), flush=True)

    with journal(args.store) if args.store else nullcontext() as owner:
        labels = PROFILES[args.profile]
        book = Percepts.recover(owner, args.profile, labels) if owner else Percepts(args.profile, labels)
        if args.demo:
            for value in demo(Activity(adaptive=args.adaptive, native=args.native), book):
                emit(value)
        elif not args.ask:
            if book.origin != "stream":
                p.error("use a separate --store for real input")
            agent = Activity(args.profile, adaptive=args.adaptive, native=args.native)
            for x, t in samples():
                result = agent.observe(x, t)
                if result is not None:
                    book.feed(result)
                    if owner and book.windows - owner.current.tick >= 16:
                        book.save(owner)
                    emit(result)
        if owner:
            book.save(owner)
        for q in args.ask:
            emit(
                dict(
                    answer=book.answer(q),
                    origin=book.origin,
                    windows=book.windows,
                    physical_authority=False,
                    sha256=owner.current.digest if owner else hashlib.sha256(book.pack()).hexdigest(),
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
