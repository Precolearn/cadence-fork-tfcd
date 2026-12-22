"""Keep a separate, bounded classroom journal alongside the original learner."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import NamedTuple

from .door_course import LESSONS, course
from .door_review import Inspection, inspect_order
from .door_words import Lexicon
from .journey import Journey
from .lesson_store import pack, restore
from .memory_scene import Pointing
from .scene_cards import Course
from .scene_inquiry import Choice, choose
from .scene_rules import LessonBook
from .tiles import Tile

DOMAINS = ("movement", "electric", "live", "sample")
MAX_TAGS = 32
MAX_POINTS = 256


class Naming(NamedTuple):
    source: str
    word: str
    form: int
    hue: int


class Definition(NamedTuple):
    code: int
    latest: int
    clues: Pointing


def check_name(source: str, word: str) -> None:
    if (
        source not in DOMAINS
        or not isinstance(word, str)
        or not re.fullmatch(r"[一-鿿a-zA-Z0-9]{1,12}", word)
    ):
        raise ValueError("invalid name")


@dataclass(slots=True)
class Notebook:
    book: LessonBook = field(default_factory=LessonBook)
    questions: list[int] = field(default_factory=list)
    points: list[Naming] = field(default_factory=list)
    void: set[int] = field(default_factory=set)
    rooms: int = 0
    journey: Journey = field(default_factory=Journey)
    reviews: dict[int, Inspection] = field(default_factory=dict)
    extended: dict[int, Inspection] = field(default_factory=dict)

    def review(self, link: int, *, advanced: bool = False) -> Inspection | None:
        for group in (self.extended,) if advanced else (self.extended, self.reviews):
            result = group.get(link)
            if result and result.at == self.journey.current.totals.seen:
                return result
        return None

    def check_order(self, link: int, *, advanced: bool = False) -> Inspection:
        item = inspect_order(self.journey.current.totals.seen, link, advanced=advanced)
        group = self.extended if advanced else self.reviews
        group[link] = item
        return item

    def ask(self, c: Course, targets: frozenset[int] = frozenset()) -> Choice | None:
        skipped = set(self.questions)
        if targets:
            skipped.update(i for i, o in enumerate(c.pool) if targets.isdisjoint(o.words))
        if len(skipped) >= len(c.pool):
            return None
        return choose(self.book, c.pool, skipped)

    def practice(self, c: Course, n: int, *, targets: frozenset[int] = frozenset()) -> int:
        if type(n) is not int or not 1 <= n <= len(c.pool):
            raise ValueError("bad practice size")
        added = 0
        for _ in range(n):
            step = self.ask(c, targets)
            if step is None:
                break
            lesson = c.lessons[step.index]
            self.book.learn(lesson.view, lesson.demonstration)
            self.questions.append(step.index)
            added += 1
        return added

    def seek(self, c: Course, requested: frozenset[int], limit: int = 16) -> int:
        """Stop as soon as the requested comparison terms have a direction."""
        if (
            type(limit) is not int
            or not 1 <= limit <= 16
            or not requested <= {c.words.long, c.words.short}
        ):
            raise ValueError("invalid comparison request")
        before = len(self.questions)
        for _ in range(limit):
            meanings = self.book.compile().lexicon
            missing = frozenset(k for k in requested if k not in meanings or not meanings[k].relative)
            if not missing or not self.practice(c, 1, targets=missing):
                break
        return len(self.questions) - before

    def names(self, domain: str) -> dict[str, Definition]:
        names: dict[str, Definition] = {}
        for i, point in enumerate(self.points):
            word = point.word
            if point.source != domain or i in self.void:
                continue
            clue = names[word].clues if word in names else Pointing()
            key = names[word].code if word in names else 100 + len(names)
            names[word] = Definition(key, i, clue.show(Tile(0, 1, point.form, point.hue)))
        return names

    def name(self, source: str, word: str, tile: Tile) -> None:
        check_name(source, word)
        existing = {(p.source, p.word) for i, p in enumerate(self.points) if i not in self.void}
        if len(self.points) >= MAX_POINTS or len(existing | {(source, word)}) > MAX_TAGS:
            raise ValueError("classroom capacity")
        self.points.append(Naming(source, word, tile.form, tile.hue))

    def retract(self, domain: str, word: str) -> None:
        check_name(domain, word)
        active = self.names(domain)
        if word not in active:
            raise ValueError("no active example")
        self.void.add(active[word].latest)

    def save(self, c: Course) -> bytes:
        doc = dict(
            version=1,
            source=c.key,
            book=pack(self.book).hex(),
            questions=self.questions,
            points=self.points,
            void=sorted(self.void),
        )
        if self.rooms:
            doc.update(rooms=self.rooms, order=course(self.rooms).model.pack().hex())
        if self.journey.current.totals.seen:
            doc.update(journey=self.journey.save())
        for key, items in (("reviews", self.reviews), ("extended", self.extended)):
            checks = [
                [k, s.token()]
                for k, s in sorted(items.items())
                if s.at == self.journey.current.totals.seen
            ]
            if checks:
                doc[key] = checks
        return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()

    @classmethod
    def load(cls, c: Course, raw: bytes) -> Notebook:
        if not raw:
            return cls()
        doc = json.loads(raw)
        if not isinstance(doc, dict) or doc.get("version") != 1 or doc.get("source") != c.key:
            raise ValueError("different classroom version")
        book = restore(bytes.fromhex(doc["book"]))
        questions = doc["questions"]
        if (
            not isinstance(questions, list)
            or len(questions) != book.lessons
            or any(type(i) is not int or not 0 <= i < len(c.lessons) for i in questions)
            or len(set(questions)) != len(questions)
        ):
            raise ValueError("invalid course history")
        check = LessonBook()
        for i in questions:
            lesson = c.lessons[i]
            check.learn(lesson.view, lesson.demonstration)
        if check != book:
            raise ValueError("inconsistent lesson history")
        points = [Naming(*row) for row in doc["points"]]
        for item in points:
            check_name(item.source, item.word)
            Pointing(1, item.form, item.hue)
        void = set(doc["void"])
        if len(points) > MAX_POINTS or any(type(i) is not int or not 0 <= i < len(points) for i in void):
            raise ValueError("invalid personal history")
        n = doc.get("rooms", 0)
        if type(n) is not int or not 0 <= n <= LESSONS:
            raise ValueError("invalid room progress")
        if n and (
            not isinstance(doc.get("order"), str)
            or len(doc["order"]) > 832
            or Lexicon.unpack(bytes.fromhex(doc["order"])) != course(n).model
        ):
            raise ValueError("inconsistent room practice")
        result = cls(book, questions, points, void, n)
        if "journey" in doc:
            result.journey = Journey.load(doc["journey"])
        for key, items in (("reviews", result.reviews), ("extended", result.extended)):
            if key not in doc:
                continue
            records = doc[key]
            if type(records) is not list or not 1 <= len(records) <= 2:
                raise ValueError("invalid order reviews")
            for row in records:
                if (
                    type(row) is not list
                    or len(row) != 2
                    or type(row[0]) is not int
                    or row[0] in items
                    or row[1] != result.check_order(row[0], advanced=key == "extended").token()
                ):
                    raise ValueError("different order review")
        if sum(len(result.names(k)) for k in DOMAINS) > MAX_TAGS or result.save(c) != raw:
            raise ValueError("inconsistent memory")
        return result
