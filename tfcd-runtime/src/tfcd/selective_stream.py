"""Read only the two accelerometers explicitly requested for the next second."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .field import read_frame
from .journal import Record, initialize, journal
from .motion_stream import MAX_LINE, decode, emit
from .movement import CHANNELS, SCALE, SECOND
from .rhythm import number
from .selective import UNIT, Attention, Estimate, Reading, Request

SCHEMA = "tfcd.attend.v1"


def cue(r: Request) -> dict[str, Any]:
    return dict(
        need=[name for i, name in enumerate(CHANNELS) if i != r.missing],
        withheld=CHANNELS[r.missing],
        eligible=[name for i, name in enumerate(CHANNELS) if (r.allowed >> i) & 1],
        risk=list(r.risk),
        denominator=UNIT,
    )


def detail(a: Estimate) -> dict[str, Any]:
    return dict(
        observed=[None if j == a.request.missing else a.measured >> j & 1 for j in range(3)],
        predicted=CHANNELS[a.request.missing],
        bit=a.hidden,
        prior=a.prior,
        score=a.likelihood,
        denominator=UNIT,
        possibilities=a.options,
        estimate=a.guess,
        changed_on_shared_sites=a.changed,
    )


@dataclass(slots=True)
class Listener:
    model: Attention = field(default_factory=Attention)
    through: int = -1

    def pack(self) -> bytes:
        return json.dumps(
            dict(schema=SCHEMA, through=self.through, model=self.model.pack()),
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")

    @classmethod
    def recover(cls, record: Record) -> Listener:
        if not record.generation and not record.tick and not record.data and not record.reserved:
            return cls()
        raw = json.loads(record.data)
        model = Attention.read(raw["model"])
        out = cls(model, number(raw["through"]))
        if (
            record.reserved
            or not record.tick
            or record.generation != record.tick
            or model.rounds != record.tick
            or out.pack() != record.data
        ):
            raise ValueError("different selective log")
        return out

    def next(self, reading: Reading, stamp: int, *, gap: bool) -> tuple[Listener, Estimate]:
        if number(stamp) <= self.through:
            raise ValueError("replayed frame")
        future = replace(self.model, counts=self.model.counts.copy())
        response = future.receive(reading, gap=gap or self.through < 0)
        return Listener(future, stamp), response


class Pair:
    """A changed time base drops the incomplete second without spending an extra decision."""

    def __init__(self, through: int):
        self.last = through
        self.dropped = 0
        self.gap = through < 0
        self.clear()

    def clear(self) -> None:
        self.sums = [(0, 0, 0, 0), (0, 0, 0, 0)]
        self.n = 0
        self.hot = 0
        self.target: Request | None = None

    def cut(self) -> None:
        self.dropped += self.n
        self.gap = True
        self.clear()

    def append(self, row: dict[str, Any], request: Request) -> Reading | None:
        if set(row) == {"segment"} and row["segment"] is True:
            self.cut()
            return None
        sensors = tuple(v for j, v in enumerate(CHANNELS) if j != request.missing)
        stamp, values, gap = read_frame(row, sensors, self.last)
        if gap:
            self.cut()
        if self.n and request != self.target:
            raise ValueError("request changed within a second")
        self.target = request
        self.last = stamp
        n = self.n = self.n + 1
        for k, (x, y, z) in enumerate(values):
            if self.hot >> k & 1:
                continue
            i, j, zq = round(x * SCALE), round(y * SCALE), round(z * SCALE)
            a, b, c, q = self.sums[k]
            a += i
            b += j
            c += zq
            q += i * i + j * j + zq * zq
            self.sums[k] = a, b, c, q
            if n * q - a * a - b * b - c * c >= n * SECOND * SCALE * SCALE:
                self.hot |= 1 << k
        if n < SECOND:
            return None
        bits: list[int | None] = [self.hot & 1, self.hot >> 1 & 1]
        bits.insert(request.missing, None)
        self.clear()
        return (bits[0], bits[1], bits[2])


def main() -> int:
    p = argparse.ArgumentParser(
        description="先請求兩個部位，再送這兩處各 25 筆。只接收資料，無裝置控制。"
    )
    p.add_argument("--store", type=Path, required=True, help="獨立的本機 POSIX 目錄，勿與研習共用")
    p.add_argument("--status", action="store_true", help="查下一次需求，不讀取串流")
    a = p.parse_args()
    try:
        if not a.status and not a.store.exists():
            a.store.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            initialize(a.store)
        with journal(a.store) as owner:
            old = Listener.recover(owner.current)
            request = old.model.request()
            pair = Pair(old.through)
            emit(
                dict(
                    kind="start",
                    second=old.model.rounds,
                    through=old.through,
                    sha256=owner.current.digest,
                    next=cue(request),
                    physical_authority=False,
                )
            )
            if a.status:
                return 0
            while raw := sys.stdin.buffer.readline(MAX_LINE + 1):
                values = pair.append(decode(raw), request)
                if values is None:
                    continue
                next_item, estimate = old.next(values, pair.last, gap=pair.gap)
                if estimate.request != request:
                    raise ValueError("changed request")
                current = owner.publish(next_item.model.rounds, next_item.pack())
                old = next_item
                request = old.model.request()
                emit(
                    dict(
                        kind="durable",
                        second=old.model.rounds,
                        through=old.through,
                        segment=pair.gap,
                        discarded=pair.dropped,
                        **detail(estimate),
                        next=cue(request),
                        sha256=current.digest,
                        physical_authority=False,
                    )
                )
                pair.gap = False
                pair.dropped = 0
            emit(
                dict(
                    kind="end",
                    pending=pair.n,
                    discarded=pair.dropped,
                    through=old.through,
                    segment=pair.gap,
                    physical_authority=False,
                )
            )
            return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, RecursionError, OverflowError):
        print("已停止。請讀回最後提交位置，核對時間、格式和本秒要求的兩個部位。", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
