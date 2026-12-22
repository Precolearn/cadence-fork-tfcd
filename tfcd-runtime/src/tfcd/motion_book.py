"""Keep one witnessed example per public timestamp, and user-given associations."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, NamedTuple

from .field import word_ok
from .grove import CAP, PER_WORD
from .motion_data import FILES, foundation, prompt
from .recipes import COUNT, integer
from .scout import Reader
from .workshop import Workshop


class Example(NamedTuple):
    tick: int
    person: int
    second: int
    word: str
    teacher: bool


class Link(NamedTuple):
    tick: int
    word: str
    place: str
    goal: int


@lru_cache(maxsize=3)
def remember(records: tuple[Example, ...]) -> Reader:
    bank = foundation()
    return Reader.build(
        bank, tuple((r.word, bank.values(prompt(r.person, r.second)[0])) for r in records)
    )


@dataclass(frozen=True, slots=True)
class MotionBook:
    examples: tuple[Example, ...] = ()
    links: tuple[Link, ...] = ()

    @property
    def reader(self) -> Reader:
        return remember(self.examples)

    def taught(self, tick: int, person: int, second: int, word: str | None) -> MotionBook:
        _, original = prompt(person, second)
        name = original if word is None else word
        if not name or not word_ok(name):
            raise ValueError("an actual demonstration or a short word is required")
        # Repeating a lesson must not give it extra weight. A correction replaces the old name.
        prior = tuple(r for r in self.examples if (r.person, r.second) != (person, second))
        same = [r for r in prior if r.word == name]
        if len(same) == PER_WORD:
            prior = tuple(r for r in prior if r != same[0])
        examples = (*prior, Example(tick, person, second, name, word is None))
        keep = {r.word for r in examples}
        if len(keep | {w for w, _ in foundation().donors}) > CAP:
            raise ValueError("no more words fit")
        return MotionBook(examples, tuple(link for link in self.links if link.word in keep))

    def forget(self, word: str) -> MotionBook:
        remaining = tuple(r for r in self.examples if r.word != word)
        if len(remaining) == len(self.examples):
            raise ValueError("no such local example")
        return MotionBook(remaining, tuple(link for link in self.links if link.word != word))

    def associate(self, tick: int, word: str, place: str, goal: int, work: Workshop) -> MotionBook:
        if not any(e.word == word for e in self.examples) or place not in work.pages:
            raise ValueError("only locally taught words can be associated")
        page = work.pages[place]
        skill = page.skills.get(integer(goal, COUNT - 1))
        if not skill or not skill.valid(page.book) or not page.trips[goal]:
            raise ValueError("only observed products can be named")
        others = tuple(link for link in self.links if link.word != word)
        return MotionBook(self.examples, (*others, Link(tick, word, place, goal)))

    def unlink(self, word: str) -> MotionBook:
        others = tuple(link for link in self.links if link.word != word)
        if len(others) == len(self.links):
            raise ValueError("word has no association")
        return MotionBook(self.examples, others)

    def pack(self) -> dict[str, Any]:
        return dict(bank=dict(FILES), examples=self.examples, links=self.links)

    @classmethod
    def read(cls, raw: dict[str, Any], clock: int, work: Workshop | None) -> MotionBook:
        records, links = raw["examples"], raw["links"]
        if raw["bank"] != FILES or len(records) > CAP * PER_WORD or len(links) > CAP:
            raise ValueError("motion evidence limits")
        seen = set()
        last = 0
        examples = []
        counts: Counter[str] = Counter()
        for tick, person, second, word, teacher in records:
            _, reference = prompt(person, second)
            if (
                type(teacher) is not bool
                or not word_ok(word)
                or (teacher and word != reference)
                or (person, second) in seen
                or not last < integer(tick, clock)
            ):
                raise ValueError("invalid teaching record")
            last = tick
            seen.add((person, second))
            counts[word] += 1
            examples.append(Example(tick, person, second, word, teacher))
        if (
            max(counts.values(), default=0) > PER_WORD
            or len(set(counts) | {w for w, _ in foundation().donors}) > CAP
        ):
            raise ValueError("out of word memory")
        ties = []
        names = set()
        ticks = {e.tick for e in examples}
        last = 0
        for tick, word, place, goal in links:
            if (
                not last < integer(tick, clock)
                or tick in ticks
                or word not in counts
                or word in names
                or work is None
                or place not in work.pages
                or not work.pages[place].trips[integer(goal, COUNT - 1)]
            ):
                raise ValueError("invalid motion association")
            last = tick
            names.add(word)
            ties.append(Link(tick, word, place, goal))
        return cls(tuple(examples), tuple(ties))
