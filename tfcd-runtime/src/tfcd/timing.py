"""Follow the live stream at transaction boundaries without inventing hidden state changes."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Self

from .duration import Cue, Interval, Table, follows
from .living import LIVE, Life
from .rhythm import number


@dataclass(frozen=True, slots=True)
class Timing:
    since: int
    skipped: int
    cursor: int
    table: Table = field(default_factory=Table)
    start: int = 0
    current: Cue | None = None

    @classmethod
    def attach(cls, life: Life) -> Self:
        if life.study.kind != LIVE:
            raise ValueError("timing requires live input")
        return cls(life.study.cursor, life.changes, life.study.cursor)

    @property
    def events(self) -> int:
        return self.skipped + self.table.rounds + int(self.current is not None)

    @property
    def age(self) -> int:
        return self.cursor - self.start if self.current else 0

    def follow(self, life: Life) -> Self:
        study = life.study
        now = study.cursor
        if study.kind != LIVE or now < self.cursor or not self.events <= life.changes <= self.events + 1:
            raise ValueError("timing lost a confirmation")
        current = self.current
        stable = study.pulse.stable
        if now == self.cursor:
            if life.changes != self.events or (current and current.mask != stable):
                raise ValueError("changed history without a measurement")
            return self
        if life.changes == self.events:
            if current and stable is None:
                # The first complete second after a cut is always a commit.
                # Its sample is excluded from the earlier exposure.
                row = Interval(current, now - 1 - self.start, False)
                table = self.table.learn(row, self.table.predict(current))
                return replace(self, cursor=now, table=table, start=0, current=None)
            if current and current.mask != stable:
                raise ValueError("missing confirmed event")
            return replace(self, cursor=now)
        event = study.history[-1]
        if event.at != now or stable != event.value:
            raise ValueError("unpublished event")
        if current:
            if event.predicted is None:
                raise ValueError("missing segment boundary")
            delay = now - self.start
            row = Interval(current, delay, True)
            table = self.table.learn(row, self.table.predict(current))
            cue = current.successor(event.value, delay)
            cue.check()
        else:
            if event.predicted is not None and (self.table.rounds or not self.skipped):
                raise ValueError("missing prior confirmation")
            table = self.table
            cue = Cue(event.value)
        return replace(self, cursor=now, table=table, start=now, current=cue)

    def pack(self) -> list[Any]:
        return [
            self.since,
            self.skipped,
            self.cursor,
            self.table.pack(),
            self.start,
            list(self.current) if self.current else None,
        ]

    @classmethod
    def read(cls, wire: list[Any], life: Life | None) -> Self:
        if not life or life.study.kind != LIVE or not isinstance(wire, list) or len(wire) != 6:
            raise ValueError("timing source unavailable")
        since, skipped, cursor, table, start, raw = wire
        stream = life.study
        if (
            number(cursor) != stream.cursor
            or number(since, cursor) < 2 * number(skipped, life.changes)
            or (raw is None) != (number(start, cursor) == 0)
            or (raw is not None and (not isinstance(raw, list) or len(raw) != 4))
        ):
            raise ValueError("invalid timing anchor")
        active = Cue(*raw) if raw is not None else None
        book = Table.read(table, cursor - since)
        result = cls(since, skipped, cursor, book, start, active)
        # Every observed change needs one tick before it can enter the risk
        # set. Crossing a gap needs a fresh pair instead. The final cut
        # itself can be just one tick, and a late attachment may see a
        # pending candidate confirmed at the very next sample.
        total = book.rounds + int(active is not None)
        required = (
            book.metrics.at_risk
            + 2 * book.rounds
            - book.metrics.seen
            + int(active is not None)
            + result.age
            + int(since == 0 and total > 0)
        )
        if (
            result.events != life.changes
            or sum(x.length for x in book.history) + result.age > cursor - since
            or required > cursor - since
            or sum(f.at > since for f in stream.history) != min(total, len(stream.history))
        ):
            raise ValueError("unaccounted time")
        if active:
            active.check()
            if (
                start <= since
                or not stream.history
                or start != stream.history[-1].at
                or stream.pulse.stable != active.mask
                or (book.history and not follows(book.history[-1], active))
                or (not book.history and active != Cue(active.mask))
            ):
                raise ValueError("invalid current timing cue")
        elif book.rounds and (stream.pulse.stable is not None or book.history[-1].changed):
            raise ValueError("unclosed interval")
        recent = stream.history[max(0, len(stream.history) - (result.events - skipped)) :]
        if recent and recent[0].at <= since:
            raise ValueError("timeline starts too early")
        rows = book.history
        if active:
            recent = recent[:-1]
        for i, event in enumerate(recent):
            row = rows[len(rows) - len(recent) + i]
            position = len(stream.history) - len(recent) - int(active is not None) + i
            later = stream.history[position + 1] if position + 1 < len(stream.history) else None
            if row.cue.mask != event.value:
                raise ValueError("time and state disagree")
            if row.changed:
                if not later or later.predicted is None or event.at + row.length != later.at:
                    raise ValueError("wrong observed interval")
            elif later:
                if later.predicted is not None or event.at + row.length + 2 > later.at:
                    raise ValueError("crossed a cut")
            elif event.at + row.length >= cursor:
                raise ValueError("missing cut")
        return result
