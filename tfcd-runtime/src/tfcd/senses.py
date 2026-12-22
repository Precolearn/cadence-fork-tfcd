"""Active questions for privately supplied motion. No frame arrays are serialized."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any, NamedTuple

from .attention import PAST, Allowance, Index, Match, Request
from .field import word_ok
from .grove import CAP, PER_WORD
from .landmarks import Anchors
from .motion_data import FILES, foundation
from .movement import Code, checked
from .rhythm import MAX, Trail, number
from .scout import coordinates, separation

SLOTS = 96
KEEP = 8
SCHEMA = "tfcd.senses.v1"


class Lesson(NamedTuple):
    tick: int
    second: int
    word: str
    code: Code


def index(examples: tuple[Lesson, ...]) -> Index:
    return Index(tuple((v.word, v.code) for v in examples))


def insert(before: tuple[Lesson, ...], new: Lesson) -> tuple[Lesson, ...]:
    """Keep at least one example per name. Drop older near-duplicates first."""
    sizes = Counter(x.word for x in before)
    if not word_ok(new.word) or len(sizes.keys() | {new.word}) > CAP:
        raise ValueError("a short name and room for it are required")
    fresh = (*before, new)
    if sizes[new.word] < PER_WORD and len(before) < SLOTS:
        return fresh
    top = max(sizes.values())
    eligible = {new.word} if sizes[new.word] >= PER_WORD else {w for w, n in sizes.items() if n == top}
    rows = [(j, v.word, coordinates(v.code)) for j, v in enumerate(fresh) if v.word in eligible]
    _, gone = min((separation(x, y), i) for i, w, x in rows for j, o, y in rows if i < j and w == o)
    return (*fresh[:gone], *fresh[gone + 1 :])


@dataclass(frozen=True, slots=True)
class Visit:
    tick: int
    second: int
    source: int
    begin: int
    end: int
    paid: int
    drift: int
    code: Code
    prior: tuple[Lesson, ...]
    closed: int = 0
    word: str | None = None

    def pack(self) -> list[Any]:
        return [
            self.tick,
            self.second,
            self.source,
            self.begin,
            self.end,
            self.paid,
            self.drift,
            self.code,
            [e.tick for e in self.prior],
            self.closed,
            self.word,
        ]

    def replay(self) -> tuple[Lesson, ...]:
        if self.word is None:
            return self.prior
        return insert(self.prior, Lesson(self.closed, self.second, self.word, self.code))

    def match(self) -> Match:
        return index(self.prior).match(self.code)


@dataclass(frozen=True, slots=True)
class Senses:
    scale: str = "raw"
    calibration: tuple[Code, ...] = ()
    session: int = 1
    through: int = -1
    trail: Trail = field(default_factory=Trail)
    observed: int = 0
    spent: int = 0
    past: tuple[Code, ...] = ()
    pages: tuple[Visit, ...] = ()
    examples: tuple[Lesson, ...] = ()
    ticket: str | None = None

    def anchors(self) -> Anchors | None:
        if self.scale == "raw" and not self.calibration:
            return None
        default = foundation().landmarks
        if default is not None:
            if self.scale == "public" and not self.calibration:
                return default
            if self.scale == "personal":
                a = Anchors(default.names, self.calibration)
                axes = {tuple(v for j, v in enumerate(x) if j % 10 >= 7) for x in a.points[:3]}
                if len(axes) == 3:
                    return a
        raise ValueError("invalid scale or calibration")

    @property
    def pending(self) -> Visit | None:
        return self.pages[-1] if self.pages and not self.pages[-1].closed else None

    @property
    def credit(self) -> int:
        return self.observed // 60 - self.spent

    def history(self) -> tuple[Code, ...]:
        return (*self.past, *(page.code for page in self.pages))[-PAST:]

    def balance(self) -> Allowance:
        return Allowance(self.observed, self.spent, self.history())

    def consider(
        self, *, tick: int, begin: int, drift: int, code: Code, match: Match, token: str
    ) -> Senses:
        if self.pending or self.observed + 5 > self.trail.elapsed:
            raise ValueError("waiting for a lesson or more observations")
        balance, req = self.balance().advance(code, match, drift)
        if not req.ask:
            return replace(self, observed=balance.elapsed)
        if not re.fullmatch("[0-9a-f]{32}", token) or match != index(self.examples).match(code):
            raise ValueError("invalid evidence or ticket")
        page = Visit(
            tick,
            self.trail.elapsed,
            self.session,
            begin,
            self.through,
            balance.elapsed,
            drift,
            code,
            self.examples,
        )
        old = self.past
        if len(self.pages) == KEEP:
            old = (*old, self.pages[0].code)[-PAST:]
        return replace(
            self,
            observed=balance.elapsed,
            spent=balance.spent,
            past=old,
            pages=(*self.pages[1 - KEEP :], page),
            ticket=token,
        )

    def request(self, visit: Visit) -> Request:
        pos = self.pages.index(visit)
        paid = self.spent - len(self.pages) + pos
        history = (*self.past, *(r.code for r in self.pages[:pos]))[-PAST:]
        _, q = Allowance(visit.paid - 5, paid, history).advance(visit.code, visit.match(), visit.drift)
        if not q.ask:
            raise ValueError("unevidenced question")
        return q

    def answer(self, tick: int, token: str, word: str | None) -> Senses:
        page = self.pending
        if (
            page is None
            or not isinstance(token, str)
            or self.ticket != token
            or number(tick) <= page.tick
        ):
            raise ValueError("stale or unknown question")
        updated = replace(page, closed=tick, word=word)
        if word is not None and not word_ok(word):
            raise ValueError("invalid name")
        return replace(self, pages=(*self.pages[:-1], updated), examples=updated.replay(), ticket=None)

    def forget(self, word: str) -> Senses:
        if self.pending:
            raise ValueError("answer or pass the open question first")
        rest = tuple(e for e in self.examples if e.word != word)
        if not word_ok(word) or len(rest) == len(self.examples):
            raise ValueError("unknown word")
        # Remove stored dictionaries, keep only the anonymous costs of previous questions.
        return replace(self, examples=rest, pages=(), past=self.history())

    def pack(self) -> dict[str, Any]:
        pool = {e.tick: e for r in self.pages for e in r.prior}
        pool.update({e.tick: e for e in self.examples})
        return dict(
            schema=SCHEMA,
            bank=FILES["motion.json"] if self.scale != "raw" else None,
            scale=self.scale,
            calibration=self.calibration,
            session=self.session,
            through=self.through,
            trail=self.trail.pack(),
            observed=self.observed,
            spent=self.spent,
            past=self.past,
            pages=[r.pack() for r in self.pages],
            lessons=[pool[k] for k in sorted(pool)],
            current=[e.tick for e in self.examples],
            ticket=self.ticket,
        )

    @classmethod
    def read(cls, row: dict[str, Any], clock: int) -> Senses:
        if row["schema"] != SCHEMA or len(row["pages"]) > KEEP or len(row["lessons"]) > SLOTS + KEEP:
            raise ValueError("invalid observation memory")
        session = number(row["session"], clock)
        through = row["through"]
        if not session or not (type(through) is int and -1 <= through <= MAX):
            raise ValueError("invalid recorder clock")
        trail = Trail.read(row["trail"])
        observed = number(row["observed"], trail.elapsed)
        spent = number(row["spent"], min(clock, observed // 60))
        past = tuple(checked(tuple(c)) for c in row["past"])
        if len(row["pages"]) > spent or len(past) != min(PAST, spent - len(row["pages"])):
            raise ValueError("unbalanced question memory")
        if len(row["calibration"]) not in (0, 4):
            raise ValueError("invalid reference count")
        calibration = tuple(checked(tuple(c)) for c in row["calibration"])
        token = row["ticket"]
        if token is not None and (not isinstance(token, str) or not re.fullmatch("[0-9a-f]{32}", token)):
            raise ValueError("invalid ticket")
        known = {}
        last = 0
        for tick, at, name, code in row["lessons"]:
            if number(tick, clock) <= last or number(at, trail.elapsed) < 60 or not word_ok(name):
                raise ValueError("bad observation")
            known[tick] = Lesson(tick, at, name, checked(tuple(code)))
            last = tick

        def select(ids: list[int], before: int, step: int) -> tuple[Lesson, ...]:
            if (
                len(ids) > SLOTS
                or any(number(k, before) not in known for k in ids)
                or ids != sorted(set(ids))
            ):
                raise ValueError("invalid testimony")
            records = tuple(known[k] for k in ids)
            if any(a.second >= b.second for a, b in pairwise(records)) or (
                records and records[-1].second > step
            ):
                raise ValueError("bad teaching order")
            index(records)
            return records

        examples = select(row["current"], clock, trail.elapsed)
        visits: list[Visit] = []
        old: tuple[Lesson, ...] | None = None
        payment = minute = source = last = 0
        finish = -1
        for j, r in enumerate(row["pages"]):
            tick, second, sid, begin, end, paid, drift, code, ids, closed, word = r
            if (
                number(tick, clock) <= last
                or number(second, trail.elapsed) < minute + 5
                or number(sid, session) < max(source, 1)
                or number(paid, min(second, observed)) < payment + 5
                or paid % 5
                or second - paid < minute - payment
            ):
                raise ValueError("invalid teaching time")
            number(drift, 1000000)
            if (
                not 124 * 32_000_000 <= number(end) - number(begin) <= 124 * 48_000_000
                or (sid == source and begin <= finish)
                or (sid == session and end > through)
            ):
                raise ValueError("invalid sensor interval")
            prior = select(ids, tick - 1, second - 1)
            if old is not None and prior != old:
                raise ValueError("observation chain changed")
            if number(closed, clock) == 0:
                if j + 1 != len(row["pages"]) or word is not None or paid != observed:
                    raise ValueError("cannot advance an open question")
            elif closed <= tick or (word is not None and not word_ok(word)):
                raise ValueError("invalid response")
            visit = Visit(
                tick, second, sid, begin, end, paid, drift, checked(tuple(code)), prior, closed, word
            )
            old = visit.replay()
            visits.append(visit)
            source, finish, minute, payment, last = sid, end, second, paid, max(tick, closed)
        if old is not None and (examples != old or trail.elapsed - minute < observed - payment):
            raise ValueError("reconstructed observations disagree")
        if len(examples) > spent:
            raise ValueError("unpaid lessons")
        result = cls(
            row["scale"],
            calibration,
            session,
            through,
            trail,
            observed,
            spent,
            past,
            tuple(visits),
            examples,
            token,
        )
        result.anchors()
        result.balance()
        if (token is None) != (result.pending is None):
            raise ValueError("unexpected open question")
        for page in visits:
            result.request(page)
        if (
            result.pack().keys() != row.keys()
            or result.pack()["bank"] != row["bank"]
            or len(result.pack()["lessons"]) != len(known)
        ):
            raise ValueError("unreferenced or altered sensor memory")
        return result
