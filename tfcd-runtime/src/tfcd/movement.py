"""Integer measurements on one nonoverlapping second of three acceleration streams."""

from __future__ import annotations

from math import isqrt
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

SECOND = 25
CHANNELS = ("torso", "arm", "leg")
SITES = ("軀幹", "手臂", "腿部")
LAGS = (1, 4, 8, 12)
SCALE = 128
BOUND = 156 * SCALE
BAND = 10
WIDTH = BAND * len(SITES)
LIMIT = 2 * isqrt(3 * BOUND * BOUND) + 2
Code: TypeAlias = tuple[int, ...]
Samples: TypeAlias = NDArray[np.int16]


def quantize(data: NDArray[np.float64]) -> Samples:
    if (
        data.ndim < 3
        or data.shape[-3:] != (SECOND, 3, 3)
        or data.dtype != np.float64
        or not np.all(np.abs(data) <= 156)
    ):
        raise ValueError("one or more full seconds at 25 Hz in m/s² required")
    return np.ascontiguousarray(np.rint(data * SCALE), dtype=np.int16)


def checked(code: Code) -> Code:
    if (
        type(code) is not tuple
        or len(code) != WIDTH
        or any(
            type(c) is not int or not (-BOUND <= c <= BOUND if j % BAND >= 7 else 0 <= c <= LIMIT)
            for j, c in enumerate(code)
        )
    ):
        raise ValueError("out of range movement record")
    return code


def describe(x: Samples) -> Code:
    """Independent scalar reference. Intermediate squares require more than 32 bits."""
    if x.shape != (SECOND, 3, 3) or x.dtype != np.int16 or x.min() < -BOUND or x.max() > BOUND:
        raise ValueError("bad quantized samples")
    out = []
    for site in range(3):
        v = x[:, site].tolist()
        powers = [a * a + b * b + c * c for a, b, c in v]
        sums = [sum(axis) for axis in zip(*v, strict=True)]
        lengths = [isqrt(i) for i in powers]
        out.append(isqrt(SECOND * sum(powers) - sum(a * a for a in sums)) // SECOND)
        out.append(max(lengths) - min(lengths))
        out.append(isqrt(SECOND * sum(a * a for a in lengths) - sum(lengths) ** 2) // SECOND)
        for lag in LAGS:
            d = sum(
                (u - p) ** 2 + (w - q) ** 2 + (z - r) ** 2
                for (u, w, z), (p, q, r) in zip(v[lag:], v[:-lag], strict=True)
            )
            out.append(isqrt(d // (SECOND - lag)))
        out.extend((t + SECOND // 2) // SECOND for t in sums)
    return checked(tuple(out))


def describe_many(x: Samples) -> NDArray[np.int32]:
    """The exact same rounding as the scalar reference, batched for offline checks."""
    if (
        x.ndim != 4
        or x.shape[1:] != (SECOND, 3, 3)
        or x.dtype != np.int16
        or not len(x)
        or x.min() < -BOUND
        or x.max() > BOUND
    ):
        raise ValueError("expected [n, 25, 3, 3] signed 16-bit samples")
    v = x.astype(np.int64)

    def root(values: NDArray[np.int64]) -> NDArray[np.int64]:
        r = np.sqrt(values).astype(np.int64)
        if np.any(r * r > values) or np.any((r + 1) ** 2 <= values):
            raise ArithmeticError("integer root")
        return r

    powers = (v * v).sum(axis=3)
    sums = v.sum(axis=1)
    lengths = root(powers)
    result = [
        root(SECOND * powers.sum(axis=1) - (sums * sums).sum(axis=2)) // SECOND,
        np.ptp(lengths, axis=1),
        root(SECOND * (lengths * lengths).sum(axis=1) - lengths.sum(axis=1) ** 2) // SECOND,
    ]
    for lag in LAGS:
        delta = v[:, lag:] - v[:, :-lag]
        result.append(root((delta * delta).sum(axis=(1, 3)) // (SECOND - lag)))
    result.extend((sums[:, :, i] + SECOND // 2) // SECOND for i in range(3))
    return np.stack(result, axis=2).reshape(len(x), WIDTH).astype(np.int32)


def caption(feature: int) -> str:
    if type(feature) is not int or not 0 <= feature < WIDTH:
        raise ValueError("unknown feature")
    site, idx = divmod(feature, BAND)
    labels = (
        "向量離散度",
        "加速度長度全距",
        "加速度長度標準差",
        *(f"{j * 40} 毫秒間隔的向量差均方根" for j in LAGS),
        "X 軸平均",
        "Y 軸平均",
        "Z 軸平均",
    )
    return SITES[site] + labels[idx]
