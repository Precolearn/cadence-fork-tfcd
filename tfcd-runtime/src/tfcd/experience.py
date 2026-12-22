"""A chronological, bounded account of speculative predictions and observed counterexamples."""

from __future__ import annotations

import hashlib
import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple, Self

from .blend import WINDOW, first
from .intervals import Debounce, movements, together
from .motifs import Motifs, Turn, Update, concrete, token
from .patterns import POSITIONS, shape
from .rest import DEN, Choice, Rest
from .rhythm import number

METER_SHA = "7a7857efe31ceae45cb721a2aa9666e6d4a09afdda2a901606234ba5ef14998b"
PUBLIC = ("movement", "electric")
SOURCES = (*PUBLIC, "live")
LAST = 16
CHANGES = ("proposed", "enabled", "suspended", "withdrawn")


@lru_cache(maxsize=2)
def tape(kind: str) -> bytes:
    if kind == "movement":
        return together(movements())
    if kind == "electric":
        b = Path(__file__).with_name("data").joinpath("electric.bin").read_bytes()
        if hashlib.sha256(b).hexdigest() != METER_SHA:
            raise ValueError("changed meter data")
        return zlib.decompress(b)
    raise ValueError("no packaged data for this stream")


class Frame(NamedTuple):
    at: int
    value: int
    predicted: int | None
    plain: int | None
    strength: int
    probe: bool
    order: str | None
    actual: str | None

    def valid(self, relative_to: int, through: int) -> bool:
        number(self.at, through)
        number(self.value, 7)
        number(self.strength, 10000)
        if self.at - relative_to < 2 or type(self.probe) is not bool:
            return False
        if self.predicted is None:
            return (
                self.plain is None
                and self.strength == 0
                and not self.probe
                and self.order is self.actual is None
            )
        number(self.predicted, 7)
        number(self.plain, 7)
        if self.order is None:
            return self.actual is None
        return (
            self.order in POSITIONS
            and self.actual in POSITIONS
            and self.actual is not None
            and self.order[:-1] == self.actual[:-1]
        )


class Incident(NamedTuple):
    at: int
    number: int
    example: int
    change: Update

    def pack(self) -> list[Any]:
        return [self.at, self.number, self.example, list(self.change)]

    @classmethod
    def read(cls, row: list[Any], through: int, count: int) -> Incident:
        at, i, code, raw = row
        change = Update(*raw)
        if change.event not in CHANGES or change.name not in POSITIONS:
            raise ValueError("unknown discovery")
        obs = concrete(code, len(change.name))
        number(change.correct, number(change.tested, 8))
        if (
            not number(i, count)
            or number(at, through) < 2 * i
            or shape(obs) != change.actual
            or change.name[:-1] != change.actual[:-1]
            or (change.event == "proposed") != (not change.tested)
            or (
                change.event == "enabled"
                and (
                    change.name != change.actual
                    or change.tested < 4
                    or 4 * change.correct < 3 * change.tested
                )
            )
            or (change.event == "suspended" and change.name == change.actual)
        ):
            raise ValueError("inconsistent discovery")
        return cls(at, i, code, change)


@dataclass(slots=True)
class Statistics:
    scored: int = 0
    hits: int = 0
    original: int = 0
    skipped: int = 0
    asked: int = 0
    matched: int = 0
    proposed: int = 0
    enabled: int = 0
    suspended: int = 0
    withdrawn: int = 0

    def pack(self) -> list[int]:
        return [
            self.scored,
            self.hits,
            self.original,
            self.skipped,
            self.asked,
            self.matched,
            self.proposed,
            self.enabled,
            self.suspended,
            self.withdrawn,
        ]

    def check(self, model: Motifs) -> None:
        if (
            not all(number(k, self.scored) >= 0 for k in self.pack()[:5])
            or not 0 <= number(self.matched) <= self.asked
            or not 0 <= self.scored <= max(0, model.total - 1)
            or sum(number(k) for k in self.pack()[6:]) > 5 * self.scored
            or self.proposed + len(model.imported) - self.withdrawn
            != sum(bool(c.rule) for c in model.rows.values())
            or self.enabled - self.suspended != len(model.qualified())
        ):
            raise ValueError("inconsistent prediction statistics")


@dataclass(slots=True)
class Experience:
    kind: str
    cursor: int = 0
    pulse: Debounce = field(default_factory=Debounce)
    engine: Rest = field(default_factory=Rest)
    ideas: Motifs = field(default_factory=Motifs)
    stats: Statistics = field(default_factory=Statistics)
    history: tuple[Frame, ...] = ()
    events: tuple[Incident, ...] = ()

    @classmethod
    def transfer(cls, source: Experience, kind: str) -> Self:
        return cls(
            kind, engine=Rest(source.engine.local), ideas=Motifs(imported=source.ideas.qualified())
        )

    @property
    def ended(self) -> bool:
        return self.kind in PUBLIC and self.cursor == len(tape(self.kind))

    def prediction(self) -> Choice | None:
        return self.engine.predict() if self.pulse.stable is not None else None

    def sample(self, value: int) -> Turn | None:
        if self.ended:
            raise ValueError("end of recording")
        first_state = self.pulse.stable is None
        pulse, confirmed = self.pulse.sample(value)
        self.cursor = number(self.cursor + 1)
        self.pulse = pulse
        if not confirmed:
            return None
        prev = self.engine.tail
        forecast = self.engine.push(value, start=first_state)
        turn = self.ideas.push(value, start=first_state)
        c = self.stats
        if forecast is not None:
            y = forecast.likely
            cold = first(forecast.original)
            confidence = 10000 * forecast.mass[y] // DEN
            c.scored += 1
            c.hits += int(value == y)
            c.original += int(value == cold)
            c.skipped += int(not forecast.using)
            c.asked += int(turn.prediction is not None)
            c.matched += int(turn.prediction is not None and turn.prediction == turn.actual)
            row = Frame(
                self.cursor, value, y, cold, confidence, forecast.using, turn.prediction, turn.actual
            )
        else:
            row = Frame(self.cursor, value, None, None, 0, False, None, None)
        self.history = (*self.history[1 - LAST :], row)
        for update in turn.changes:
            setattr(c, update.event, getattr(c, update.event) + 1)
            concrete_path = (*prev[1 - len(update.name) :], value)
            item = Incident(self.cursor, self.ideas.total, token(concrete_path), update)
            self.events = (*self.events[1 - LAST :], item)
        return turn

    def pack(self) -> dict[str, Any]:
        return dict(
            kind=self.kind,
            cursor=self.cursor,
            pulse=list(self.pulse),
            engine=self.engine.pack(),
            ideas=self.ideas.pack(),
            stats=self.stats.pack(),
            history=[list(i) for i in self.history],
            events=[i.pack() for i in self.events],
        )

    @classmethod
    def read(cls, data: dict[str, Any]) -> Self:
        kind = data["kind"]
        if kind not in SOURCES:
            raise ValueError("invalid source")
        cursor = number(data["cursor"])
        ideas = Motifs.read(data["ideas"])
        engine = Rest.read(data["engine"])
        stats = Statistics(*data["stats"])
        stats.check(ideas)
        pulse = Debounce.read(data["pulse"])
        if (
            (kind in PUBLIC and cursor > len(tape(kind)))
            or not engine.economy
            or engine.tail != ideas.tail
            or ideas.total > cursor // 2
            or len(engine.memory.events) != min(ideas.total, WINDOW)
            or (pulse.stable is not None and (not ideas.tail or pulse.stable != ideas.tail[-1]))
        ):
            raise ValueError("conflicting observation histories")
        history = tuple(Frame(*v) for v in data["history"])
        events = tuple(Incident.read(r, cursor, ideas.total) for r in data["events"])
        if len(history) != min(ideas.total, LAST) or len(events) != min(sum(stats.pack()[6:]), LAST):
            raise ValueError("wrong observation archive")
        after = (ideas.total - len(history)) * 2
        for r, e in zip(history, engine.memory.events[-LAST:], strict=True):
            if (
                not r.valid(after, cursor)
                or r.value != e % 8
                or (r.predicted is None) != (e >= 8)
                or (kind in PUBLIC and tape(kind)[r.at - 1] != r.value)
            ):
                raise ValueError("unexpected event")
            after = r.at
        previous = 0
        for item in events:
            if item.at < previous:
                raise ValueError("unordered evidence")
            previous = item.at
        result = cls(kind, cursor, pulse, engine, ideas, stats, history, events)
        if result.pack() != data:
            raise ValueError("invalid observation memory")
        return result
