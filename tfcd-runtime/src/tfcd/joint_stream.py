"""A local request/response channel for a changing subset of three inputs."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from .field import read_frame
from .joint import HIDDEN, VISIBLE, Estimate, Joint, Plan
from .joint_rules import POSSIBLE, Deduction, Relations, dependencies
from .journal import Record, initialize, journal
from .motion_stream import MAX_LINE, decode, emit
from .movement import CHANNELS, SCALE, SECOND
from .rhythm import number
from .selective import UNIT, Reading

SCHEMA = "tfcd.joint.v1"
SYMBOLS = ("a", "b", "c")
INPUTS = {"bits": SYMBOLS, "motion": CHANNELS}


def names(mask: int, channels: tuple[str, ...]) -> list[str]:
    return [channels[i] for i in VISIBLE[mask]]


def ask(req: Plan, channels: tuple[str, ...]) -> dict[str, Any]:
    return dict(
        need=names(req.mask, channels),
        kind=req.kind,
        risk=req.risks,
        cost=req.cost,
        threshold=req.threshold,
        denominator=UNIT,
    )


def catalogue(rules: Relations, channels: tuple[str, ...]) -> list[dict[str, Any]]:
    return [
        dict(
            target=channels[i],
            inputs=names(7 ^ (1 << i), channels),
            code=r.code,
            depends=names(dependencies(i, r.code), channels) if r.code is not None else None,
            enabled=r.promoted,
            retired=r.lost,
            rows=[list(w) if w else None for w in r.rows],
        )
        for i, r in enumerate(rules.tables)
    ]


def alternatives(d: Deduction, channels: tuple[str, ...]) -> dict[str, Any]:
    return dict(
        possible=POSSIBLE[d.observed],
        under_remaining_rules=POSSIBLE[d.compatible],
        implied=names(d.constrained, channels),
        contradicted=names(d.conflict, channels),
    )


def hypothetical(rules: Relations, question: str, channels: tuple[str, ...]) -> dict[str, Any]:
    if len(question) != 3 or any(k not in "?01" for k in question):
        raise ValueError("expected three slots, using 0, 1 or ?")
    a, b, c = [None if k == "?" else int(k) for k in question]
    return alternatives(rules.project((a, b, c)), channels)


def detail(est: Estimate, channels: tuple[str, ...]) -> dict[str, Any]:
    return dict(
        observed=[None if i in HIDDEN[est.plan.mask] else est.measured >> i & 1 for i in range(3)],
        marginal_scores=est.scores,
        denominator=UNIT,
        estimated=est.proposed,
        without_rules=est.direct,
        changed_on_shared_sites=est.changed,
        new=names(est.promoted, channels),
        **alternatives(est.reasoning, channels),
    )


def reading(mask: int, bits: int) -> Reading:
    a, b, c = (bits >> i & 1 if mask >> i & 1 else None for i in range(3))
    return a, b, c


@dataclass(slots=True)
class Feed:
    mode: str
    through: int = -1
    learner: Joint = field(default_factory=Joint)

    @property
    def channels(self) -> tuple[str, ...]:
        return INPUTS[self.mode]

    def pack(self) -> bytes:
        return json.dumps(
            dict(schema=SCHEMA, mode=self.mode, through=self.through, mind=self.learner.pack()),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")

    @classmethod
    def read(cls, record: Record, mode: str | None = None) -> Self:
        if mode is not None and mode not in INPUTS:
            raise ValueError("invalid stream type")
        if record == Record(0, 0, 0, bytes(32), b""):
            return cls(mode or "motion")
        raw = json.loads(record.data)
        if (
            raw["mode"] not in INPUTS
            or (mode is not None and raw["mode"] != mode)
            or record.reserved
            or not record.generation
            or record.tick != record.generation
        ):
            raise ValueError("wrong joint stream")
        feed = cls(raw["mode"], number(raw["through"]), Joint.read(raw["mind"]))
        if (
            feed.learner.schedule.rounds != record.tick
            or feed.learner.schedule.method != "adaptive"
            or feed.through + 1 < record.tick
            or feed.pack() != record.data
        ):
            raise ValueError("inconsistent joint state")
        return feed

    def show(self) -> dict[str, Any]:
        book = self.learner.schedule
        return dict(
            mode=self.mode,
            channels=self.channels,
            step=book.rounds,
            through=self.through,
            next=ask(self.learner.request(), self.channels),
            joint=book.joint,
            counts=[book.seen(i) for i in range(3)],
            rules=catalogue(self.learner.rules, self.channels),
        )


class Window:
    """One request per round. A gap discards an unfinished round without changing the request."""

    def __init__(self, feed: Feed):
        self.last = feed.through
        self.gap = self.last < 0
        self.channels = feed.channels
        self.plan = feed.learner.request()
        self.discarded = 0
        self.clear()

    def clear(self) -> None:
        self.n = 0
        self.sums = [(0, 0, 0, 0)] * 3

    def cut(self) -> None:
        self.discarded += self.n
        self.clear()
        self.gap = True

    def append(self, row: dict[str, Any]) -> Reading | None:
        if set(row) == {"segment"} and row["segment"] is True:
            self.cut()
            return None
        mask = self.plan.mask
        selected = tuple(names(mask, self.channels))
        bits = 0
        if self.channels == SYMBOLS:
            if set(row) != {"at", *selected}:
                raise ValueError("expected requested bits and ordinal")
            at = number(row["at"])
            if at <= self.last:
                raise ValueError("out of order")
            for i in VISIBLE[mask]:
                bits |= number(row[self.channels[i]], 1) << i
            self.gap = self.gap or at != self.last + 1
        else:
            at, values, gap = read_frame(row, selected, self.last)
            if gap:
                self.cut()
            self.n += 1
            for i, (x, y, z) in zip(VISIBLE[mask], values, strict=True):
                a, b, c, p = self.sums[i]
                u, v, w = round(x * SCALE), round(y * SCALE), round(z * SCALE)
                self.sums[i] = (a + u, b + v, c + w, p + u * u + v * v + w * w)
            if self.n < SECOND:
                self.last = at
                return None
            for i in VISIBLE[mask]:
                a, b, c, p = self.sums[i]
                if SECOND * p - a * a - b * b - c * c >= SECOND * SECOND * SCALE * SCALE:
                    bits |= 1 << i
        self.last = at
        self.clear()
        return reading(mask, bits)


def main() -> int:
    parser = argparse.ArgumentParser(description="先讀要求，再送一至三路觀測。推測只供檢查，不觸發裝置。")
    parser.add_argument("--store", type=Path, required=True, help="這組輸入專用的 Linux 目錄")
    parser.add_argument("--bits", action="store_true", help="直接接收 a、b、c 的二元值與樣本序號 at")
    parser.add_argument("--min-step", type=int, default=0, help="拒絕早於此提交序號的記憶")
    op = parser.add_mutually_exclusive_group()
    op.add_argument("--status", action="store_true", help="只讀取進度與學到的規律")
    op.add_argument("--given", metavar="01?", help="以 0、1 及 ? 表示三路已知與未知，僅做假設推演")
    args = parser.parse_args()
    read_only = args.status or args.given is not None
    try:
        floor = number(args.min_step)
        if not read_only and not floor and not args.store.exists():
            args.store.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            initialize(args.store)
        with journal(args.store, min_generation=floor) as owner:
            mode = "bits" if args.bits else None if read_only else "motion"
            feed = Feed.read(owner.current, mode)
            preview = (
                None
                if args.given is None
                else hypothetical(feed.learner.rules, args.given, feed.channels)
            )
            emit(
                dict(
                    kind="status" if read_only else "start",
                    sha256=owner.current.digest,
                    given=args.given,
                    inference=preview,
                    physical_authority=False,
                    **feed.show(),
                )
            )
            if read_only:
                return 0
            window = Window(feed)
            while raw := sys.stdin.buffer.readline(MAX_LINE + 1):
                obs = window.append(decode(raw))
                if obs is None:
                    continue
                estimate = feed.learner.receive(obs, gap=window.gap)
                if estimate.plan != window.plan:
                    raise ValueError("request changed during acquisition")
                feed.through = window.last
                current = owner.publish(feed.learner.schedule.rounds, feed.pack())
                emit(
                    dict(
                        kind="durable",
                        step=current.tick,
                        sha256=current.digest,
                        through=window.last,
                        segment=window.gap,
                        discarded=window.discarded,
                        next=ask(feed.learner.request(), feed.channels),
                        active=names(feed.learner.rules.active(), feed.channels),
                        physical_authority=False,
                        **detail(estimate, feed.channels),
                    )
                )
                window = Window(feed)
            emit(
                dict(
                    kind="end",
                    pending=window.n,
                    discarded=window.discarded,
                    through=feed.through,
                    segment=window.gap,
                    physical_authority=False,
                )
            )
            return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, RecursionError, OverflowError):
        print("已停止。請核對已提交位置、格式與要求的輸入。用 --status 查看下一筆要求。", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
