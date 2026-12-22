"""Learn small monotone cause/effect models using only observations at a test port.

The learner never receives the recipe graph, the assignment of names to abstract
roles or the mapping of button numbers to lamps. A rule is its antichain of
minimal sufficient input sets. Integers represent sets of lamp indices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from typing import Any

COUNT = 8
SLOTS = tuple(range(COUNT))
ALL = (1 << COUNT) - 1
RULES: tuple[tuple[int, ...], ...] = (
    (0,),
    *((1 << x,) for x in SLOTS),
    *((1 << x | 1 << y,) for x, y in combinations(SLOTS, 2)),
    *((1 << x, 1 << y) for x, y in combinations(SLOTS, 2)),
)
IDS = {terms: i for i, terms in enumerate(RULES)}
LEGAL = tuple(
    sum(1 << i for i, terms in enumerate(RULES) if all(not (term >> k) & 1 for term in terms))
    for k in SLOTS
)
ACCEPT = tuple(
    sum(1 << i for i, terms in enumerate(RULES) if any(q & mask == q for q in terms))
    for mask in range(ALL + 1)
)
MARKS = ("甲", "乙", "丙")
INDEXES = tuple(sorted(range(ALL + 1), key=lambda n: (n.bit_count(), n)))
LIMIT = 1 << 54


def integer(value: object, maximum: int = LIMIT) -> int:
    if type(value) is not int or value < 0 or value > maximum:
        raise ValueError("invalid workshop number")
    return value


def members(bits: int) -> tuple[int, ...]:
    return tuple(k for k in SLOTS if bits >> k & 1)


def certain(choices: int) -> int | None:
    return choices.bit_length() - 1 if choices.bit_count() == 1 else None


def word(value: object) -> str:
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 10
        or not all("\u4e00" <= s <= "\u9fff" for s in value)
    ):
        raise ValueError("a short Chinese name is required")
    return value


@dataclass(frozen=True, slots=True)
class Flash:
    lamp: int
    name: str
    mark: str

    def __post_init__(self) -> None:
        integer(self.lamp, COUNT - 1)
        word(self.name)
        if self.mark not in ("", *MARKS):
            raise ValueError("unknown anchor")


@dataclass(frozen=True, slots=True)
class Test:
    tick: int
    mask: int
    ok: bool

    def __post_init__(self) -> None:
        integer(self.mask, ALL)
        if not integer(self.tick) or type(self.ok) is not bool:
            raise ValueError("invalid test")

    def pack(self) -> list[Any]:
        return [self.tick, self.mask, self.ok]

    def filter(self, choices: int) -> int:
        compatible = ACCEPT[self.mask]
        return choices & (compatible if self.ok else ~compatible)


@dataclass(slots=True)
class Switch:
    key: int
    identity: Flash
    discovered: int
    epoch: int = 0
    evidence: list[Test] = field(default_factory=list)
    recent: Test | None = None
    choices: int = field(init=False)
    retired: int | None = None

    def __post_init__(self) -> None:
        integer(self.key, COUNT - 1)
        if not integer(self.discovered):
            raise ValueError("unknown observation time")
        self.choices = LEGAL[self.identity.lamp]

    @property
    def lamp(self) -> int:
        return self.identity.lamp

    @property
    def known(self) -> int | None:
        return certain(self.choices)

    def record(self, seen: Test) -> bool:
        """Keep the strict reductions and a single most recent reading."""
        last = self.recent.tick if self.recent else self.discovered
        if seen.tick <= last or seen.mask >> self.lamp & 1:
            raise ValueError("invalid observation order or outcome already present")
        compatible = seen.filter(self.choices)
        contradiction = not compatible
        if contradiction:
            # A single observed disagreement suspends this switch only.
            # A retained identifier is descriptive, never restored as live evidence.
            compatible = seen.filter(LEGAL[self.lamp])
            if not compatible:
                raise ValueError("no supported monotone explanation")
            self.retired = self.known
            self.epoch += 1
            self.evidence = []
        if contradiction or compatible != self.choices:
            self.evidence.append(seen)
        self.choices = compatible
        self.recent = seen
        return contradiction

    def pack(self) -> list[Any]:
        return [
            self.key,
            self.lamp,
            self.identity.name,
            self.identity.mark,
            self.discovered,
            self.epoch,
            [q.pack() for q in self.evidence],
            None if self.recent is None else self.recent.pack(),
            self.retired,
        ]

    @classmethod
    def read(cls, row: list[Any], clock: int) -> Switch:
        key, lamp, name, mark, when, epoch, tests, last, retired = row
        switch = cls(key, Flash(lamp, name, mark), integer(when, clock))
        switch.epoch = integer(epoch, clock - when)
        if retired is not None:
            if not switch.epoch or not LEGAL[lamp] >> integer(retired, len(RULES) - 1) & 1:
                raise ValueError("invalid retired rule")
            switch.retired = retired
        if len(tests) > LEGAL[lamp].bit_count() - 1 or (epoch and not tests):
            raise ValueError("too many premises or missing counterexample")
        for raw in tests:
            trial = Test(*raw)
            old = switch.choices
            if trial.tick > clock or switch.record(trial) or old == switch.choices:
                raise ValueError("inconsistent test history")
        if last is not None:
            recent = Test(*last)
            if recent.tick > clock or recent.tick <= when:
                raise ValueError("future observation")
            if switch.recent != recent and switch.record(recent):
                raise ValueError("contradiction in memory")
        if row != switch.pack():
            raise ValueError("unreconstructable test")
        return switch


@dataclass(frozen=True, slots=True)
class Question:
    key: int
    mask: int
    yes: int
    no: int
    borrowed: bool = False


@lru_cache(maxsize=4096)
def partition(lamp: int, choices: int) -> tuple[int, int, int]:
    """Minimize the larger possible remainder, preferring fewer active inputs."""
    best = (0, ALL, 0, 0)
    n = choices.bit_count()
    for mask in INDEXES:
        if mask >> lamp & 1:
            continue
        yes = (choices & ACCEPT[mask]).bit_count()
        if min(yes, n - yes) > best[0]:
            best = (min(yes, n - yes), mask, yes, n - yes)
        if best[0] == n // 2:
            break
    if best[0] == 0:
        raise ValueError("indistinguishable rule set")
    return best[1:]


@dataclass(slots=True)
class Notebook:
    switches: dict[int, Switch] = field(default_factory=dict)

    @property
    def anchors(self) -> tuple[int, ...]:
        return tuple(next(s.lamp for s in self.switches.values() if s.identity.mark == m) for m in MARKS)

    @property
    def calibrated(self) -> bool:
        return len(self.switches) == COUNT

    @property
    def chart(self) -> tuple[int, ...] | None:
        if not self.calibrated or any(s.known is None for s in self.switches.values()):
            return None
        return tuple(self.at(i).choices.bit_length() - 1 for i in SLOTS)

    def at(self, lamp: int) -> Switch:
        for switch in self.switches.values():
            if switch.lamp == lamp:
                return switch
        raise ValueError("not yet observed")

    def add(self, key: int, value: Flash, tick: int) -> None:
        if key in self.switches:
            raise ValueError("already calibrated")
        for other in self.switches.values():
            if (
                other.lamp == value.lamp
                or other.identity.name == value.name
                or (value.mark and other.identity.mark == value.mark)
            ):
                raise ValueError("ambiguous signal")
        if len(self.switches) == COUNT - 1:
            present = {s.identity.mark for s in self.switches.values()}
            if not set(MARKS) <= present | {value.mark}:
                raise ValueError("insufficient common marks")
        self.switches[key] = Switch(key, value, tick)

    def ask(self) -> Question:
        for k in SLOTS:
            if k not in self.switches:
                return Question(k, ALL, 0, 0)
        candidates = [s for s in self.switches.values() if s.known is None]
        if not candidates:
            raise ValueError("no unresolved switch")
        s = max(candidates, key=lambda t: (t.choices.bit_count(), -t.key))
        return Question(s.key, *partition(s.lamp, s.choices))

    def learn(self, key: int, mask: int, signal: Flash | None, tick: int) -> bool:
        integer(mask, ALL)
        if key not in self.switches:
            if signal is None or mask != ALL:
                raise ValueError("missing calibration")
            self.add(key, signal, tick)
            return False
        s = self.switches[key]
        if signal and signal != s.identity:
            raise ValueError("changed button binding")
        return s.record(Test(tick, mask, signal is not None))

    def pack(self) -> list[Any]:
        return [self.switches[k].pack() for k in sorted(self.switches)]

    @classmethod
    def read(cls, value: list[Any], clock: int) -> Notebook:
        ret = cls()
        if len(value) > COUNT:
            raise ValueError("workshop size")
        for row in value:
            port = Switch.read(row, clock)
            ret.add(port.key, port.identity, port.discovered)
            ret.switches[port.key] = port
        if value != ret.pack():
            raise ValueError("unsorted observations")
        return ret
