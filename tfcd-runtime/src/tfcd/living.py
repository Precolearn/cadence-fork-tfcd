"""One bounded cycle of observation, hypothesis revision, initiative and intervention."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import permutations
from typing import Any, NamedTuple, Self

from .experience import METER_SHA, Experience, tape
from .motifs import Claim, Turn, concrete
from .patterns import DOMAIN, POSITIONS, shape
from .play import BUDGET, Attempt, Goal, Map
from .play_space import INSTRUMENTS, Device
from .rhythm import number

LIBRARY = 16
WORDS = 12
REMEMBER = 12
PAUSE = 32
ROOMS = tuple(INSTRUMENTS)
SOURCE = "movement"
HOUSE = "electric"
LIVE = "live"
OPTIONS = ((SOURCE,), (SOURCE, HOUSE), (LIVE,))


def word_ok(s: object) -> bool:
    return (
        isinstance(s, str)
        and bool(re.fullmatch(r"[一-鿿a-z0-9]{1,12}", s))
        and not any(
            q in s
            for q in (
                "先",
                "再",
                "接著",
                "避開",
                "在",
                "做",
                "嗎",
                "怎麼",
                "什麼",
                "哪",
                "如果",
                "為什麼",
                "然後",
                "記得",
                "執行",
                "試走",
                "下一步",
                "預測",
                "詞典",
                "反例",
                "最近的規律",
                "進度",
                "幫助",
                "接下來",
                "規律",
                "最近猜錯",
                "猜下一個",
                "下一個",
                "你是誰",
                "有成功",
                "試過",
                "的意思",
                "的例子",
                "撤回",
                *INSTRUMENTS.values(),
            )
        )
    )


class Proof(NamedTuple):
    """A dated page of prospective checks. Archiving never adds to the current score."""

    kind: str
    at: int
    rule: str
    samples: tuple[int, ...]

    @classmethod
    def capture(cls, x: Experience, c: Claim) -> Proof:
        if not c.ready:
            raise ValueError("no confirmed relation")
        return cls(x.kind, x.cursor, c.rule, c.cases[-len(c.tests) :])

    def pack(self) -> list[Any]:
        return [self.kind, self.at, self.rule, list(self.samples)]

    @classmethod
    def read(cls, row: list[Any], stream: dict[str, Experience]) -> Proof:
        kind, t, rule, items = row
        if (
            kind not in stream
            or number(t, stream[kind].cursor) < 2 * len(items)
            or rule not in POSITIONS
            or not 4 <= len(items) <= 8
        ):
            raise ValueError("unsupported order")
        cases = [shape(concrete(x, len(rule))) for x in items]
        if (
            any(k[:-1] != rule[:-1] for k in cases)
            or cases[-1] != rule
            or cases.count(rule) * 4 < 3 * len(items)
        ):
            raise ValueError("unsupported prediction")
        return cls(kind, t, rule, tuple(items))


@dataclass(slots=True)
class Chamber:
    toy: Device
    graph: Map
    passed: int = 0
    blocked: int = 0
    last: int = 0
    done: int = 0
    refused: int = 0
    incomplete: int = 0

    @classmethod
    def build(cls, kind: str, seed: int) -> Self:
        toy = Device.create(kind, seed)
        return cls(toy, Map(toy.sense()))

    def status(self, name: str) -> str:
        bit = 1 << POSITIONS[name]
        return "done" if self.passed & bit else "impossible" if self.blocked & bit else "untested"

    def attempt(self, goal: Goal, rounds: int, capacity: int) -> Attempt:
        result = self.graph.attempt(goal, self.toy.press, limit=capacity)
        self.last = rounds
        solo = len(goal.words) == 1 and goal.avoid is None
        key = 1 << POSITIONS[goal.words[0]]
        if result.decision == "changed":
            self.passed = self.blocked = 0
        elif result.decision == "done":
            self.done += 1
            if solo:
                self.passed |= key
        elif result.decision == "impossible":
            self.refused += 1
            if solo:
                self.blocked |= key
        else:
            self.incomplete += 1
        return result

    @property
    def attempts(self) -> int:
        return self.done + self.refused + self.incomplete + self.graph.revisions

    def pack(self) -> list[Any]:
        return [
            self.toy.pack(),
            self.graph.pack(),
            self.passed,
            self.blocked,
            self.last,
            self.done,
            self.refused,
            self.incomplete,
        ]

    @classmethod
    def read(cls, value: list[Any], clock: int) -> Self:
        t, g, ok, no, last, a, b, c = value
        out = cls(
            Device.read(t),
            Map.read(g),
            number(ok, DOMAIN),
            number(no, DOMAIN),
            number(last, clock),
            number(a, clock),
            number(b, clock),
            number(c, clock),
        )
        if (
            out.graph.here != out.toy.sense()
            or ok & no
            or ok.bit_count() > a
            or no.bit_count() > b
            or (no and out.graph.known < 32)
            or bool(last) != bool(out.attempts)
            or out.attempts > last
            or out.graph.pressed > out.attempts * BUDGET
        ):
            raise ValueError("inconsistent experiment counts")
        return out


class Trial(NamedTuple):
    tick: int
    kind: str
    at: int
    room: str
    auto: bool
    attempt: Attempt

    def pack(self) -> list[Any]:
        return [self.tick, self.kind, self.at, self.room, self.auto, self.attempt.pack()]

    @classmethod
    def read(cls, raw: list[Any], current: dict[str, Experience], after: int, clock: int) -> Trial:
        i, kind, at, room, auto, attempt = raw
        if (
            room not in INSTRUMENTS
            or kind not in current
            or type(auto) is not bool
            or (not number(at, current[kind].cursor) and (auto or kind != HOUSE))
            or number(i, clock) <= after
        ):
            raise ValueError("unexpected experience")
        return cls(i, kind, at, room, auto, Attempt.read(attempt))


class Intention(NamedTuple):
    room: str
    goal: Goal
    motive: str


@dataclass(slots=True)
class Life:
    streams: dict[str, Experience]
    rooms: dict[str, Chamber]
    clock: int = 0
    credit: int = 0
    spent: int = 0
    combined: int = 0
    through: int = -1
    pages: tuple[Proof, ...] = ()
    named: dict[str, Proof] = field(default_factory=dict)
    history: tuple[Trial, ...] = ()

    @classmethod
    def create(cls, *, live: bool = False, seed: int = 829501) -> Self:
        kind = LIVE if live else SOURCE
        return cls(
            {kind: Experience(kind)}, {k: Chamber.build(k, seed + 31 * i) for i, k in enumerate(ROOMS)}
        )

    @property
    def study(self) -> Experience:
        return self.streams[HOUSE] if HOUSE in self.streams else next(iter(self.streams.values()))

    @property
    def changes(self) -> int:
        return sum(s.ideas.total for s in self.streams.values())

    def basis(self, word: str) -> Proof | None:
        if word in self.named:
            return self.named[word]
        for source in (self.study, *self.streams.values()):
            claim = source.ideas.rows.get(word[:-1])
            if claim is not None and claim.rule == word and claim.ready:
                return Proof.capture(source, claim)
        for v in (*reversed(self.pages), *self.named.values()):
            if v.rule == word:
                return v
        return None

    def remember(self, word: str, rule: str) -> None:
        if (
            not word_ok(word)
            or not isinstance(rule, str)
            or rule not in POSITIONS
            or word in self.named
            or len(self.named) >= WORDS
        ):
            raise ValueError("name unavailable")
        entry = self.basis(rule)
        if not entry or any(v.rule == rule for v in self.named.values()):
            raise ValueError("name needs a distinct observed meaning")
        self.named[word] = entry
        self.clock = number(self.clock + 1)

    def forget(self, word: str) -> None:
        if word not in self.named:
            raise ValueError("unknown name")
        del self.named[word]
        self.clock = number(self.clock + 1)

    def shift(self, room: str) -> None:
        # Changing the simulator sends no information to the learner.
        self.rooms[room].toy.switch()
        self.clock = number(self.clock + 1)

    def witness(self, value: int) -> Turn | None:
        current = self.study
        result = current.sample(value)
        if result is None:
            return None
        self.credit = min(BUDGET, self.credit + 1)
        for update in result.changes:
            if update.event == "enabled":
                page = Proof.capture(current, current.ideas.rows[update.name[:-1]])
                rest = tuple(p for p in self.pages if p.rule != update.name)
                self.pages = (*rest[1 - LIBRARY :], page)
        return result

    def choose(self) -> Intention | None:
        if self.credit < 16:
            return None
        current = self.study.ideas
        active = current.qualified()
        if not active:
            return None
        # Prefer a novel application of a live claim, distributing experiments between instruments.
        order = sorted(ROOMS, key=lambda k: (self.rooms[k].last, ROOMS.index(k)))
        words = sorted(active, key=lambda s: (-current.rows[s[:-1]].latest, len(s), s))
        for name in words:
            for key in order:
                if self.rooms[key].status(name) == "untested":
                    return Intention(key, Goal((name,)), "new")
        if self.changes - self.combined < PAUSE:
            return None
        old = {(record.room, record.attempt.goal.words) for record in self.history}
        for key in order:
            usable = [w for w in words if self.rooms[key].status(w) == "done"]
            for a, b in permutations(usable, 2):
                if (key, (a, b)) not in old:
                    return Intention(key, Goal((a, b)), "compose")
        if self.changes - self.combined >= 4 * PAUSE:
            for key in order:
                for name in words:
                    if self.rooms[key].status(name) == "done":
                        return Intention(key, Goal((name,)), "check")
        return None

    def practice(self, room: str, goal: Goal, *, auto: bool = False) -> Trial:
        if room not in self.rooms or type(auto) is not bool:
            raise ValueError("unknown room")
        if auto:
            allowed = self.choose()
            if not allowed or (room, goal) != (allowed.room, allowed.goal):
                raise ValueError("unsupported initiative")
            if allowed.motive != "new":
                self.combined = self.changes
        elif not all(self.basis(v) for v in goal.words):
            raise ValueError("no retained example for this order")
        self.clock = number(self.clock + 1)
        trip = self.rooms[room].attempt(goal, self.clock, self.credit if auto else BUDGET)
        if auto:
            self.credit -= len(trip.steps)
            self.spent += len(trip.steps)
        x = self.study
        record = Trial(self.clock, x.kind, x.cursor, room, auto, trip)
        self.history = (*self.history[1 - REMEMBER :], record)
        return record

    def next_domain(self) -> None:
        prior = self.study
        if prior.kind != SOURCE or not prior.ended:
            raise ValueError("observe the full source first")
        self.streams[HOUSE] = Experience.transfer(prior, HOUSE)
        self.clock = number(self.clock + 1)

    def step(self) -> str:
        action = self.choose()
        if action is not None:
            self.practice(action.room, action.goal, auto=True)
            return action.motive
        x = self.study
        if x.kind == LIVE:
            return "wait"
        if x.ended:
            if x.kind == HOUSE:
                return "finished"
            self.next_domain()
            return "transfer"
        self.clock = number(self.clock + 1)
        samples = tape(x.kind)
        ceiling = min(len(samples), x.cursor + (300 if x.kind == SOURCE else 3600))
        limit = x.ideas.total + 12
        while x.cursor < ceiling and x.ideas.total < limit:
            if self.witness(samples[x.cursor]) is not None and self.choose() is not None:
                break
        return "observe"

    def listen(self, value: int, through: int) -> Trial | None:
        if self.study.kind != LIVE or number(through) <= self.through:
            raise ValueError("out of order live observation")
        self.clock = number(self.clock + 1)
        self.through = through
        change = self.witness(value)
        if change is not None and (action := self.choose()):
            return self.practice(action.room, action.goal, auto=True)
        return None

    def pack(self) -> dict[str, Any]:
        return dict(
            schema="tfcd.life.v1",
            meter=METER_SHA if HOUSE in self.streams else None,
            streams={k: e.pack() for k, e in self.streams.items()},
            rooms={k: v.pack() for k, v in self.rooms.items()},
            clock=self.clock,
            credit=self.credit,
            spent=self.spent,
            combined=self.combined,
            through=self.through,
            pages=[v.pack() for v in self.pages],
            named={k: v.pack() for k, v in self.named.items()},
            history=[t.pack() for t in self.history],
        )

    @classmethod
    def read(cls, d: dict[str, Any]) -> Self:
        order = next((names for names in OPTIONS if set(names) == set(d["streams"])), None)
        if not order or set(d["rooms"]) != set(ROOMS):
            raise ValueError("unknown area")
        streams = {k: Experience.read(d["streams"][k]) for k in order}
        clock = number(d["clock"])
        rooms = {k: Chamber.read(d["rooms"][k], clock) for k in ROOMS}
        if any(v.kind != k for k, v in streams.items()) or any(v.toy.kind != k for k, v in rooms.items()):
            raise ValueError("mislabeled history")
        first = streams[order[0]]
        if first.engine.source.rows or first.ideas.imported:
            raise ValueError("source did not start blank")
        if HOUSE in streams:
            target = streams[HOUSE]
            if (
                not first.ended
                or target.engine.source.rows != first.engine.local.rows
                or sorted(target.ideas.imported) != list(first.ideas.qualified())
            ):
                raise ValueError("different source transferred")
        through = d["through"]
        if (
            type(through) is not int
            or through < -1
            or through >= 2**63
            or (through >= 0) != (LIVE in streams and first.cursor > 0)
        ):
            raise ValueError("unconfirmed timestamp")
        total = sum(q.ideas.total for q in streams.values())
        out = cls(
            streams,
            rooms,
            clock,
            number(d["credit"], BUDGET),
            number(d["spent"], total),
            number(d["combined"], total),
            through,
        )
        attempts = sum(v.attempts for v in rooms.values())
        if (
            out.credit + out.spent > total
            or out.spent > sum(v.graph.pressed for v in rooms.values())
            or attempts > clock
            or len(d["history"]) != min(REMEMBER, attempts)
            or len(d["pages"]) > LIBRARY
            or len(d["named"]) > WORDS
            or any(not word_ok(w) for w in d["named"])
        ):
            raise ValueError("excess cost or missing evidence")
        out.pages = tuple(Proof.read(p, streams) for p in d["pages"])
        out.named = {w: Proof.read(p, streams) for w, p in d["named"].items()}
        if any(
            len({v.rule for v in pool}) != len(pool) for pool in (out.pages, tuple(out.named.values()))
        ):
            raise ValueError("duplicate names")
        prev = 0
        seen: dict[str, Trial] = {}
        for r in d["history"]:
            trial = Trial.read(r, streams, prev, clock)
            earlier = seen.get(trial.room)
            if earlier and earlier.attempt.seen[-1] != trial.attempt.start:
                raise ValueError("interrupted simulator path")
            out.history = (*out.history, trial)
            seen[trial.room] = trial
            prev = trial.tick
        for k, item in seen.items():
            if rooms[k].last != item.tick or item.attempt.seen[-1] != rooms[k].graph.here:
                raise ValueError("missing last interaction")
        if out.pack() != d:
            raise ValueError("invalid memory")
        return out
