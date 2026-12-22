"""A shared measurement language defined by four recorded reference words."""

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt
from statistics import median

from .field import word_ok
from .grove import Examples
from .movement import BAND, LIMIT, SITES, WIDTH, Code, caption, checked

RATIO = 512
COSINE = 1024


def projection(a: Code, b: Code) -> int:
    """Truncate toward zero, keeping signed permutations exactly equivalent."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    length = isqrt(sum(u * u for u in a) * sum(u * u for u in b))
    if not length:
        return 0
    return (1 if dot >= 0 else -1) * (COSINE * abs(dot) // length)


@dataclass(frozen=True, slots=True)
class Anchors:
    names: tuple[str, ...]
    points: tuple[Code, ...]

    def __post_init__(self) -> None:
        if (
            len(self.names) != 4
            or len(set(self.names)) != 4
            or not all(word_ok(w) for w in self.names)
            or len(self.points) != 4
        ):
            raise ValueError("four distinct reference words required")
        for c in self.points:
            checked(c)
        for start in range(0, WIDTH, BAND):
            if any(not any(r[start + 7 : start + BAND]) for r in self.points[:3]):
                raise ValueError("no reference direction")
            if min(self.points[3][start : start + 7]) <= 0:
                raise ValueError("reference motion too small")

    @classmethod
    def learn(cls, names: tuple[str, ...], examples: Examples) -> Anchors:
        if len(examples) > 128:
            raise ValueError("too many reference samples")
        points = []
        for w in names:
            rows = [checked(v) for word, v in examples if word == w]
            if not rows:
                raise ValueError("missing example for " + w)
            points.append(tuple(round(median(a)) for a in zip(*rows, strict=True)))
        return cls(names, tuple(points))

    def transform(self, code: Code, *, scale: bool = True) -> Code:
        v = list(checked(code))
        for start in range(0, WIDTH, BAND):
            axes = slice(start + 7, start + BAND)
            v[axes] = [projection(code[axes], p[axes]) for p in self.points[:3]]
            if scale:
                for i in range(start, start + 7):
                    v[i] = min(LIMIT, code[i] * RATIO // self.points[3][i])
        return checked(tuple(v))

    def term(self, col: int) -> str:
        label = caption(col)
        k = col % BAND
        if k < 7:
            return f"{label}相當於「{self.names[-1]}」的倍數"
        return f"{SITES[col // BAND]}平均方向與「{self.names[k - 7]}」的相似度"
