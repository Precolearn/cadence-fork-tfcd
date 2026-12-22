"""Small, revisable concepts and evidence of actual simulator attempts."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

from .induction import State, point
from .motion_data import FILES
from .pattern_review import Review
from .pattern_samples import example, pool
from .patterns import DOMAIN, MAX, MIN, POSITIONS, SHAPES, Meaning, Split, shape
from .worlds import NAMES, SIZE

WORDS = 8
LIMIT = 24
TRIPS = 12
SCHEMA = "tfcd.patterns.v1"
TEACHERS = ("home", "back", "fresh", "loop", "detour")


def name(s: object) -> str:
    if not isinstance(s, str) or not re.fullmatch(r"[a-zA-Z0-9一-鿿]{1,12}", s):
        raise ValueError("a short single name required")
    return s


def stamp(raw: object, after: int, through: int) -> int:
    if type(raw) is not int or not after < raw <= through:
        raise ValueError("out of order")
    return raw


class Label(NamedTuple):
    tick: int
    key: str
    yes: bool
    teacher: str

    @classmethod
    def load(cls, v: list[Any], prev: int, now: int) -> Label:
        t, k, y, who = v
        if type(y) is not bool or k not in pool():
            raise ValueError("not a public observation")
        if who != "manual" and (who not in TEACHERS or y != example(who, pool()[k])):
            raise ValueError("incorrect automatic lesson")
        return cls(stamp(t, prev, now), k, y, who)


@dataclass(frozen=True, slots=True)
class Concept:
    word: str
    labels: tuple[Label, ...] = ()

    def __post_init__(self) -> None:
        name(self.word)
        if len(self.labels) > LIMIT or len({v.key for v in self.labels}) != len(self.labels):
            raise ValueError("duplicate lesson or word limit")

    def theory(self, cutoff: int | None = None) -> Meaning:
        return Meaning.fit((v.key, v.yes) for v in self.labels if cutoff is None or v.tick <= cutoff)

    def mixed(self) -> bool:
        return len({v.yes for v in self.labels}) == 2

    def review(self) -> Review:
        return Review.fit((v.key, v.yes) for v in self.labels)

    def ask(self) -> Split | None:
        if len(self.labels) >= LIMIT:
            return None
        return self.review().ask(pool())

    def revise(self, key: str, yes: bool | None, who: str, when: int) -> Concept:
        old = next((v for v in self.labels if v.key == key), None)
        if old is None:
            q = self.ask()
            if q is None or q.key != key or yes is None:
                raise ValueError("unexpected question")
        elif who != "manual" or old.yes == yes:
            raise ValueError("a correction must change the label")
        lessons = tuple(v for v in self.labels if v.key != key)
        if yes is not None:
            fresh = Label.load([when, key, yes, who], self.labels[-1].tick if self.labels else 0, when)
            lessons = (*lessons, fresh)
        return Concept(self.word, lessons)

    def omit(self, key: str) -> Meaning:
        if not any(v.key == key for v in self.labels):
            raise ValueError("missing response")
        return Meaning.fit((v.key, v.yes) for v in self.labels if v.key != key)

    def conflicts(self) -> tuple[str, ...]:
        """One irreducible conflicting subset. It does not identify which label is wrong."""
        if self.theory().possible:
            return ()
        group = list(self.labels)
        for row in self.labels:
            alternate = [v for v in group if v != row]
            if not Meaning.fit((v.key, v.yes) for v in alternate).possible:
                group = alternate
        return tuple(v.key for v in group)

    def alternatives(self) -> tuple[str, ...]:
        """Every single removal that could restore consistency, never a correction by itself."""
        if self.theory().possible:
            return ()
        return tuple(row.key for row in self.labels if self.omit(row.key).possible)


class Goal(NamedTuple):
    word: str
    second: str = ""
    negate: bool = False

    def words(self) -> tuple[str, ...]:
        if (
            type(self.negate) is not bool
            or self.second == self.word
            or (self.second == "" and self.negate)
        ):
            raise ValueError("two different words required")
        if self.second == "":
            return (name(self.word),)
        return name(self.word), name(self.second)

    def phrase(self) -> str:
        first = "「" + self.word + "」"
        return first + (
            ("但不符合" if self.negate else "且符合") + "「" + self.second + "」" if self.second else ""
        )


class Intent(NamedTuple):
    meanings: tuple[Meaning, ...]
    negate: bool
    taught: frozenset[str]
    ready: bool

    def judge(self, s: str) -> bool | None:
        values = [r.read(s) for r in self.meanings]
        if self.negate and values[1] is not None:
            values[1] = not values[1]
        if False in values:
            return False
        return None if None in values else True


@dataclass(frozen=True, slots=True)
class Trial:
    tick: int
    world: str
    goal: Goal
    keys: tuple[int, ...]
    expected: tuple[State, ...]
    seen: tuple[State, ...]
    source: str

    @property
    def success(self) -> bool:
        return self.seen == self.expected

    @property
    def start(self) -> int:
        return self.tick - len(self.seen) + 1

    @property
    def key(self) -> str:
        return shape(self.expected)

    def pack(self) -> list[Any]:
        return [self.tick, self.world, self.goal, self.keys, self.expected, self.seen, self.source]

    @classmethod
    def load(cls, item: list[Any], earlier: int, now: int) -> Trial:
        t, world, goal, keys, expected, seen, digest = item
        if world not in NAMES or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("not a trial source")
        if (
            not MIN <= len(expected) <= MAX
            or len(keys) + 1 != len(expected)
            or not 2 <= len(seen) <= len(expected)
        ):
            raise ValueError("not a complete trial")
        if any(type(k) is not int or not 0 <= k <= 3 for k in keys):
            raise ValueError("unknown key")
        v = cls(
            stamp(t, earlier, now),
            world,
            Goal(*goal),
            tuple(keys),
            tuple(point(x, SIZE) for x in expected),
            tuple(point(x, SIZE) for x in seen),
            digest,
        )
        v.goal.words()
        shape(v.expected)
        if (
            v.start < earlier
            or v.seen[:-1] != v.expected[: len(v.seen) - 1]
            or (not v.success and v.seen[-1] == v.expected[len(v.seen) - 1])
        ):
            raise ValueError("interrupted trial lacked a contradiction")
        return v


class Practice(NamedTuple):
    world: str
    goal: Goal
    attempts: int = 0
    missed: int = 0
    last: int = 0
    orders: int = 0

    def add(self, t: Trial) -> Practice:
        if t.world != self.world or t.goal != self.goal or t.start < self.last:
            raise ValueError("different or superseded trial")
        bit = 1 << POSITIONS[t.key] if t.success else 0
        return Practice(
            self.world,
            self.goal,
            self.attempts + 1,
            self.missed + int(not t.success),
            t.tick,
            self.orders | bit,
        )

    def completed(self) -> frozenset[str]:
        return frozenset(s for i, s in enumerate(SHAPES) if self.orders >> i & 1)

    @classmethod
    def read(cls, row: list[Any], now: int) -> Practice:
        w, goal, count, missed, last, mask = row
        stamp(last, 0, now)
        stamp(count, 0, last)
        stamp(missed, -1, count)
        stamp(mask, -1, DOMAIN)
        if w not in NAMES or bool(count - missed) != bool(mask) or mask.bit_count() > count - missed:
            raise ValueError("bad practice counts")
        task = Goal(*goal)
        task.words()
        return cls(w, task, count, missed, last, mask)


@dataclass(frozen=True, slots=True)
class PatternBook:
    words: tuple[Concept, ...] = ()
    trials: tuple[Trial, ...] = ()
    older: tuple[Practice, ...] = ()

    def totals(self) -> dict[tuple[str, Goal], Practice]:
        past = {(v.world, v.goal): v for v in self.older}
        for t in self.trials:
            key = (t.world, t.goal)
            past[key] = past.get(key, Practice(*key)).add(t)
        return past

    def get(self, word: str) -> Concept:
        for v in self.words:
            if v.word == word:
                return v
        return Concept(name(word))

    def intent(self, goal: Goal, cutoff: int | None = None) -> Intent:
        entries = tuple(self.get(w) for w in goal.words())
        if cutoff is not None:
            entries = tuple(
                Concept(v.word, tuple(row for row in v.labels if row.tick <= cutoff)) for v in entries
            )
        views = tuple(v.review() for v in entries)
        return Intent(
            tuple(r.near for r in views),
            goal.negate,
            frozenset(row.key for v in entries for row in v.labels),
            all(v.mixed() for v in entries) and all(r.exact.possible for r in views),
        )

    def forget(self, word: str) -> PatternBook:
        if not self.get(word).labels:
            raise ValueError("not a learned word")
        return PatternBook(
            tuple(v for v in self.words if v.word != word),
            tuple(t for t in self.trials if word not in t.goal.words()),
            tuple(p for p in self.older if word not in p.goal.words()),
        )

    def teach(self, word: str, key: str, yes: bool | None, who: str, tick: int) -> PatternBook:
        old = self.get(word)
        if not old.labels and len(self.words) >= WORDS:
            raise ValueError("no more word slots")
        current = old.revise(key, yes, who, tick)
        others = tuple(v for v in self.words if v.word != word)
        if not current.labels:
            return self.forget(word)
        affected = next((v.tick for v in old.labels if v.key == key), None)
        retain = tuple(
            t for t in self.trials if affected is None or affected > t.start or word not in t.goal.words()
        )
        older = tuple(
            p for p in self.older if affected is None or affected > p.last or word not in p.goal.words()
        )
        return PatternBook((*others, current), retain, older)

    def tried(self, journey: Trial) -> PatternBook:
        prior = self.trials[-1].tick if self.trials else max((p.last for p in self.older), default=0)
        Trial.load(journey.pack(), prior, journey.tick)
        intent = self.intent(journey.goal, journey.start)
        if not intent.ready or intent.judge(journey.key) is not True:
            raise ValueError("no agreement on this path")
        previous = self.older
        if len(self.trials) == TRIPS:
            drop = self.trials[0]
            past = {(v.world, v.goal): v for v in previous}
            key = (drop.world, drop.goal)
            past[key] = past.get(key, Practice(*key)).add(drop)
            previous = tuple(sorted(past.values(), key=lambda p: p.last))
        return replace(self, trials=(*self.trials[1 - TRIPS :], journey), older=previous)

    def pack(self) -> dict[str, Any]:
        return dict(
            schema=SCHEMA,
            bank=FILES["motion.bin"],
            words=[[v.word, v.labels] for v in self.words],
            trials=[t.pack() for t in self.trials],
            older=list(self.older),
        )

    @classmethod
    def read(cls, raw: dict[str, Any], now: int) -> PatternBook:
        if (
            raw["schema"] != SCHEMA
            or raw["bank"] != FILES["motion.bin"]
            or not 1 <= len(raw["words"]) <= WORDS
            or len(raw["trials"]) > TRIPS
            or len(raw["older"]) > len(NAMES) * WORDS * (2 * WORDS - 1)
        ):
            raise ValueError("bad sequence memory")
        labels = set()
        words: list[Concept] = []
        seen: set[str] = set()
        for word, items in raw["words"]:
            if name(word) in seen or not 1 <= len(items) <= LIMIT:
                raise ValueError("bad sequence names")
            seen.add(word)
            rows: list[Label] = []
            for item in items:
                v = Label.load(item, rows[-1].tick if rows else 0, now)
                if v.tick in labels:
                    raise ValueError("duplicate observation")
                rows.append(v)
                labels.add(v.tick)
            words.append(Concept(word, tuple(rows)))
        past: dict[tuple[str, Goal], Practice] = {}
        last = 0
        spent = 0
        book = cls(tuple(words))
        for row in raw["older"]:
            p = Practice.read(row, now)
            key = (p.world, p.goal)
            spent += 2 * p.attempts - p.missed
            if key in past or p.last <= last or p.last in labels or spent > p.last:
                raise ValueError("inconsistent practice counts")
            # A more recent lesson may invalidate a historical conclusion. The counters have
            # no authority to approve any action. Only the current rules can do that.
            if not all(
                book.get(w).labels and book.get(w).labels[0].tick < p.last for w in p.goal.words()
            ):
                raise ValueError("practice without a word")
            past[key] = p
            last = p.last
        book = replace(book, older=tuple(past.values()))
        for row in raw["trials"]:
            run = Trial.load(row, book.trials[-1].tick if book.trials else 0, now)
            if any(run.start < t <= run.tick for t in labels):
                raise ValueError("overlapping instruction and action")
            book = book.tried(run)
        return book
