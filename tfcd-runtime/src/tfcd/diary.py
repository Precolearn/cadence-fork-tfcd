"""A public stream, a shared dictionary and short, exactly replayable memories."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

from .attention import MINUTE, PAST, SECONDS, Allowance, Index, Request, Survey, average
from .field import word_ok
from .grove import CAP, PER_WORD
from .motion_book import Example, MotionBook
from .motion_data import DURATIONS, FILES, foundation, prompt
from .movement import Code
from .recipes import integer

PAGES = 32
POOL = CAP * PER_WORD + PAGES
SOURCES = ("open", "custom", "public", "absent", "passed", "changed", "protected")
LAST = (1 << 63) - 1


@lru_cache(maxsize=512)
def reading(person: int, at: int) -> Code:
    return foundation().values(prompt(person, at)[0])


def recent(person: int, stop: int) -> tuple[Code, ...]:
    return tuple(reading(person, i) for i in range(max(0, stop - SECONDS), stop))


@lru_cache(maxsize=512)
def context(person: int, stop: int) -> Code:
    return average(recent(person, stop))


@lru_cache(maxsize=12)
def index(records: tuple[Example, ...]) -> Index:
    return Index(tuple((r.word, context(r.person, r.second + 1)) for r in records))


@dataclass(frozen=True, slots=True)
class Cursor:
    cycle: int = 1
    person: int = 1
    stop: int = 0
    spent: int = 0
    questions: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if integer(self.cycle, LAST) < 1 or integer(self.person, len(DURATIONS)) < 1:
            raise ValueError("invalid recording")
        if (integer(self.stop, self.length) % SECONDS and self.stop != self.length) or len(
            self.questions
        ) != min(PAST, integer(self.spent, self.stop // MINUTE)):
            raise ValueError("invalid time or budget")
        prev = 0
        for i, t in enumerate(self.questions, start=1 + self.spent - len(self.questions)):
            if integer(t, self.stop) < i * MINUTE or t % SECONDS or t <= prev:
                raise ValueError("question asked too early")
            prev = t

    @property
    def length(self) -> int:
        return DURATIONS[self.person - 1]

    @property
    def finished(self) -> bool:
        return self.person == len(DURATIONS) and self.stop == self.length

    def pack(self) -> list[Any]:
        return [self.cycle, self.person, self.stop, self.spent, list(self.questions)]

    @classmethod
    def unpack(cls, raw: list[Any]) -> Cursor:
        cycle, person, stop, spent, questions = raw
        return cls(cycle, person, stop, spent, tuple(questions))

    def next_file(self) -> Cursor:
        if self.finished or self.stop != self.length:
            raise ValueError("not at recording boundary")
        return Cursor(self.cycle, self.person + 1)

    def debit(self) -> Cursor:
        return replace(self, spent=self.spent + 1, questions=(*self.questions, self.stop)[-PAST:])

    def follows(self, previous: Cursor) -> bool:
        """Forgetting a page cannot restore credit or change an earlier payment."""
        if (self.cycle, self.person) != (previous.cycle, previous.person):
            return (self.cycle, self.person) > (previous.cycle, previous.person)
        extra = self.spent - previous.spent
        if self.stop < previous.stop or not 0 <= extra <= (self.stop - previous.stop) // SECONDS:
            return False
        shared = max(0, len(self.questions) - extra)
        if shared and previous.questions[-shared:] != self.questions[:shared]:
            return False
        return all(t > previous.stop for t in self.questions[shared:])

    def survey(self, examples: tuple[Example, ...]) -> Survey:
        balance = Allowance(
            self.stop, self.spent, tuple(context(self.person, end) for end in self.questions)
        )
        return Survey(index(examples), balance=balance, recent=recent(self.person, self.stop))


def too_full(book: MotionBook, word: str) -> bool:
    return len({word} | {r.word for r in book.examples} | {n for n, _ in foundation().donors}) > CAP


def outcome(
    book: MotionBook, cursor: Cursor, source: str, tick: int, name: str | None
) -> tuple[MotionBook, str, str | None]:
    person, second = cursor.person, cursor.stop - 1
    if source == "passed":
        if name is not None:
            raise ValueError("no label for a skipped turn")
        return book, "passed", None
    if source == "custom":
        if name is None or not word_ok(name):
            raise ValueError("invalid movement name")
        return book.taught(tick, person, second, name), "custom", name
    if source != "public" or name is not None:
        raise ValueError("unknown teaching instruction")
    # Recorded names become available only after a public teacher was requested.
    ref = prompt(person, second)[1]
    if not ref:
        return book, "absent", None
    old = next((r for r in book.examples if (r.person, r.second) == (person, second)), None)
    same = [r for r in book.examples if r.word == ref]
    if (
        (old and not old.teacher)
        or (len(same) == PER_WORD and old not in same and not same[0].teacher)
        or too_full(book, ref)
    ):
        return book, "protected", None
    return book.taught(tick, person, second, None), "public", ref


@dataclass(frozen=True, slots=True)
class Page:
    tick: int
    at: Cursor
    prior: tuple[Example, ...]
    result: str = "open"
    completed: int = 0
    word: str | None = None

    def evidence(self) -> Request:
        agent = replace(self.at, stop=self.at.stop - SECONDS).survey(self.prior)
        for x in recent(self.at.person, self.at.stop):
            ev = agent.observe(x)
        if ev.request is None or not ev.request.ask:
            raise ValueError("not an earned question")
        return ev.request

    def replay(self) -> MotionBook:
        book = MotionBook(self.prior)
        if self.result in ("open", "changed", "passed"):
            return book
        public = self.result != "custom"
        new, verdict, word = outcome(
            book, self.at, "public" if public else "custom", self.completed, None if public else self.word
        )
        if verdict != self.result or word != self.word:
            raise ValueError("different evidence")
        return new

    def pack(self) -> list[Any]:
        return [
            self.tick,
            self.at.pack(),
            [e.tick for e in self.prior],
            self.result,
            self.completed,
            self.word,
        ]

    def cites(self, word: str) -> bool:
        return self.word == word or any(e.word == word for e in self.prior)


def pool(pages: tuple[Page, ...]) -> dict[int, Example]:
    return {r.tick: r for page in pages for r in page.prior}


@dataclass(frozen=True, slots=True)
class Diary:
    cursor: Cursor = Cursor()
    pages: tuple[Page, ...] = ()

    @property
    def pending(self) -> bool:
        return bool(self.pages and self.pages[-1].result == "open")

    def advance(self, tick: int, book: MotionBook, *, seconds: int = 240) -> Diary:
        if self.pending or self.cursor.finished:
            raise ValueError("resolve the question or begin another replay")
        if integer(seconds, 240) < 5 or seconds % 5:
            raise ValueError("choose five-second intervals")
        at = self.cursor
        if at.stop == at.length:
            at = at.next_file()
        agent = at.survey(book.examples)
        end = min(at.length, at.stop + seconds)
        for i in range(at.stop, end):
            ev = agent.observe(reading(at.person, i))
            if ev.request and ev.request.ask:
                page = Page(tick, replace(at, stop=i + 1), book.examples)
                pages = (*self.pages, page)[-PAGES:]
                while len(pool(pages)) > POOL:
                    pages = pages[1:]
                return Diary(page.at.debit(), pages)
        return replace(self, cursor=replace(at, stop=end))

    def reply(
        self, book: MotionBook, tick: int, source: str, word: str | None = None
    ) -> tuple[Diary, MotionBook]:
        if not self.pending or self.pages[-1].prior != book.examples:
            raise ValueError("no current question")
        page = self.pages[-1]
        updated, result, name = outcome(book, page.at, source, tick, word)
        final = replace(page, result=result, completed=tick, word=name)
        return replace(self, pages=(*self.pages[:-1], final)), updated

    def again(self) -> Diary:
        if not self.cursor.finished or self.pending:
            raise ValueError("replay is still active")
        return Diary(Cursor(self.cursor.cycle + 1), self.pages)

    def changed(self, tick: int, forgot: str | None = None) -> Diary:
        pages = self.pages
        if self.pending:
            pages = (*pages[:-1], replace(pages[-1], completed=tick, result="changed"))
        if forgot is not None:
            pages = tuple(p for p in pages if not p.cites(forgot))
        return replace(self, pages=pages)

    def pack(self) -> dict[str, Any]:
        examples = pool(self.pages)
        return dict(
            source=FILES,
            cursor=self.cursor.pack(),
            lessons=[examples[k] for k in sorted(examples)],
            pages=[p.pack() for p in self.pages],
        )

    @classmethod
    def read(cls, raw: dict[str, Any], clock: int, current: MotionBook) -> Diary:
        if raw["source"] != FILES or len(raw["pages"]) > PAGES or len(raw["lessons"]) > POOL:
            raise ValueError("wrong recording bank or excessive history")
        cursor = Cursor.unpack(raw["cursor"])
        if cursor.cycle > clock + 1 or cursor.spent > clock:
            raise ValueError("impossible replay clock")
        catalog = {integer(row[0], clock): row for row in raw["lessons"]}
        if len(catalog) != len(raw["lessons"]):
            raise ValueError("repeated example")
        for e in current.examples:
            if e.tick in catalog and list(e) != catalog[e.tick]:
                raise ValueError("changed historical example")
        pages: list[Page] = []
        previous = Cursor()
        replay: MotionBook | None = None
        last = 0
        place = (0, 0, 0)
        for i, (tick, pos, prior, result, end, word) in enumerate(raw["pages"]):
            at = Cursor.unpack(pos)
            moment = (at.cycle, at.person, at.stop)
            if (
                not (
                    last < integer(tick, clock)
                    and place < moment <= (cursor.cycle, cursor.person, cursor.stop)
                )
                or result not in SOURCES
            ):
                raise ValueError("invalid historical order")
            if at.stop < MINUTE or at.stop % SECONDS or len(prior) > CAP * PER_WORD:
                raise ValueError("invalid question")
            if not at.follows(previous) or at.spent >= tick:
                raise ValueError("inconsistent spending history")
            if any(integer(k, tick - 1) not in catalog for k in prior):
                raise ValueError("unavailable historical evidence")
            refs = [catalog[k] for k in prior]
            old = MotionBook.read(dict(bank=FILES, examples=refs, links=[]), tick - 1, None)
            if replay is not None and tick == last + 1 and replay.examples != old.examples:
                raise ValueError("missing or invented teaching")
            page = Page(tick, at, old.examples, result, end, word)
            if result == "open":
                if (
                    i != len(raw["pages"]) - 1
                    or integer(end, clock) != 0
                    or old.examples != current.examples
                    or cursor != at.debit()
                ):
                    raise ValueError("stale question")
            elif integer(end, clock) < tick:
                raise ValueError("answer cannot precede the question")
            if result in ("open", "changed", "passed") and word is not None:
                raise ValueError("unexpected label")
            page.evidence()
            replay = page.replay()
            if result == "changed":
                replay = None
            if end == clock and replay is not None and replay.examples != current.examples:
                raise ValueError("final lesson does not match current memory")
            if result in ("custom", "public"):
                assert replay is not None
                new = replay.examples[-1]
                if new.tick in catalog and list(new) != catalog[new.tick]:
                    raise ValueError("history differs from replay")
                if any(e.tick == new.tick and e != new for e in current.examples):
                    raise ValueError("current word differs from history")
            previous = at.debit()
            pages.append(page)
            last = max(tick, end)
            place = moment
        if not cursor.follows(previous) or sorted(pool(tuple(pages))) != list(catalog):
            raise ValueError("inconsistent payments or extra evidence")
        return cls(cursor, tuple(pages))
