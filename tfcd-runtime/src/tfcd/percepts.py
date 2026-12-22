"""A small book of sensor predictions. Neither labels nor raw samples are asserted as facts."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .journal import Journal


def zero() -> list[int]:
    return [0] * 6


@dataclass(slots=True)
class Percepts:
    profile: str
    labels: tuple[str, ...]
    origin: str = "stream"
    count: list[int] = field(default_factory=zero)
    predictions: list[list[int]] = field(default_factory=lambda: [zero() for _ in range(6)])
    history: list[list[int]] = field(default_factory=list)
    reused: int = 0
    # Never bridge time gaps or a restart with a fabricated transition.
    _active: int = -1
    _candidate: int = -1
    _sequence: int = -1
    _last: int = -1

    @property
    def windows(self) -> int:
        return sum(self.count)

    def feed(self, row: dict[str, Any]) -> None:
        if row["profile"] != self.profile or row["physical_authority"] is not False:
            raise ValueError("stream mismatch")
        stamp, stream, age = row["stamp_ns"], row["stream"], row["reused_windows"]
        if (
            any(type(x) is not int for x in (stamp, stream, age))
            or not self._last < stamp < 2**63
            or not stream >= 0
            or not 0 <= age <= 3
            or self.windows >= 2**63 - 1
        ):
            raise ValueError("observation order")
        key = self.labels.index(row["activity"])
        if self._sequence != stream:
            self._active = self._candidate = -1
        self._last, self._sequence = stamp, stream
        self.count[key] += 1
        if age:
            self.reused += 1
            return
        if self._candidate == key and key != self._active:
            if self._active >= 0:
                self.predictions[self._active][key] += 1
            self._active = key
            self.history.append([self.windows, key])
            self.history = self.history[-48:]
        self._candidate = key

    def pack(self) -> bytes:
        return json.dumps(
            dict(
                version=1,
                origin=self.origin,
                profile=self.profile,
                labels=self.labels,
                count=self.count,
                predictions=self.predictions,
                history=self.history,
                reused=self.reused,
            ),
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()

    @classmethod
    def recover(cls, owner: Journal, profile: str, labels: tuple[str, ...]) -> Percepts:
        value = cls(profile, labels)
        r = owner.current
        if not r.data and not r.tick:
            return value
        d = json.loads(r.data)
        if d.get("origin") not in ("stream", "uci-demo"):
            raise ValueError("unknown stream source")
        value.origin = d["origin"]
        value.count, value.predictions, value.history, value.reused = (
            d["count"],
            d["predictions"],
            d["history"],
            d["reused"],
        )
        if (
            len(value.predictions) != 6
            or len(value.history) > 48
            or type(value.reused) is not int
            or not 0 <= value.reused <= r.tick
            or any(
                len(row) != 6 or any(type(n) is not int or not 0 <= n <= r.tick for n in row)
                for row in [value.count, *value.predictions]
            )
            or any(row[i] or 2 * sum(row) > value.count[i] for i, row in enumerate(value.predictions))
            or value.windows != r.tick
            or 2 * sum(map(sum, value.predictions)) > r.tick - value.reused
        ):
            raise ValueError("invalid activity record")
        previous = 0
        for t, k in value.history:
            if (
                type(t) is not int
                or type(k) is not int
                or not previous + 2 <= t <= r.tick
                or not 0 <= k < 6
                or value.count[k] < 2
            ):
                raise ValueError("invalid activity history")
            previous = t
        if value.pack() != r.data:
            raise ValueError("wrong profile or noncanonical book")
        return value

    def save(self, owner: Journal) -> None:
        if owner.current.tick > self.windows:
            raise ValueError("stale book")
        if owner.current.tick != self.windows:
            owner.publish(self.windows, self.pack())

    def answer(self, q: str) -> str:
        if not 1 <= len(q.strip()) <= 128:
            raise ValueError("question")
        if any(w in q for w in ("焦耳", "電量", "能源", "能耗")):
            return f"共重用 {self.reused} 個靜止窗的預測。這裡沒有電表讀值。"
        if self.windows and ("最多" in q or "統計" in q):
            n = max(self.count)
            names = [self.labels[j] for j, v in enumerate(self.count) if v == n]
            prefix = "各" if len(names) > 1 else "共"
            return f"{self.windows} 個窗中，最多的預測為「{'、'.join(names)}」，{prefix} {n} 個窗。全部視窗中有 {self.reused} 個重用先前預測。"
        if not self.history:
            return "還沒有連續兩次完整計算都一致的活動預測。"
        t, k = self.history[-1]
        if "下一" in q or "接著" in q:
            counts = self.predictions[k]
            total = sum(counts)
            if total < 4 or max(counts) * 2 <= total:
                return f"從「{self.labels[k]}」離開的紀錄有 {total} 次，證據不足，先不預測。"
            return f"在 {total} 次已記錄的分類變化中，有 {max(counts)} 次由「{self.labels[k]}」轉為「{self.labels[counts.index(max(counts))]}」。"
        if any(s in q for s in ("最近", "看到", "觀察", "記得", "記憶", "狀態", "活動")):
            return f"上次連續兩次完整計算確認的新片段在第 {t} 個窗，模型判為「{self.labels[k]}」。這是歷史分類，不能斷定現在的動作。"
        return "可以問「最近觀察到什麼」、「哪種活動最多」或「接著可能是什麼」。"
