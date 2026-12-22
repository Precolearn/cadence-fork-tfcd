"""An ongoing local exercise, independent from the held-out environment.

A bounded journal includes the learner at both ends of a short replay window.
Only the evaluator sees the phase, uncorrupted success, and road map.
"""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from typing import Any, NamedTuple

from .door_course import HUES, LABELS, LINKS, PALETTE, Room, Simulator, cell, room
from .door_walk import walk
from .door_words import Words
from .investigation import choose
from .successor import Successor

WINDOW = 24
LIMIT = 2**32 - 1
BUDGET = 64
GOALS = ("one", "learn", "forecast")
STEPS = (0, 1, 2, 3, 4, 5, 0, 1, 4, 2, 5, 3, 0, 1)


class Challenge(NamedTuple):
    message: Room
    space: Room


def options(n: int, *, review: int | None = None) -> tuple[Challenge, ...]:
    """Offer a fresh mix of two-clause and single-clause rooms. No exposed phase ID."""
    if type(n) is not int or not 0 <= n < LIMIT:
        raise ValueError("out of local exercises")
    if review is not None and (type(review) is not int or not 0 <= review < 24):
        raise ValueError("invalid supplementary exercise")
    suffix = b"" if review is None else b"/review/" + bytes([review])
    stage = STEPS[max(0, (n - 8) // 24) % len(STEPS)]
    candidates = []
    for i in range(4):
        key = hashlib.sha256(b"tfcd.journey.1/" + n.to_bytes(4, "little") + suffix + bytes([i])).digest()
        template = room(key[0] % 64)
        a, b = sorted(template.doors, key=lambda x: key[1 + x[2]])[:2]
        mode = key[7] % 3
        text = Room(template.start, template.doors, mode, a[2], b[2])
        markers = tuple((j + stage) % 6 for j in range(6))
        mapped = tuple((x, y, markers[c]) for x, y, c in text.doors)
        order = 3 - mode if mode and stage % 2 else mode
        space = Room(text.start, mapped, order, markers[text.first], markers[text.second])
        candidates.append(Challenge(text, space))
    return tuple(candidates)


def faulty(n: int) -> bool:
    return n % 29 == 16 or 185 <= n % 336 <= 187


@dataclass(frozen=True, slots=True)
class Totals:
    seen: int = 0
    hits: int = 0
    faults: int = 0
    changes: int = 0
    checks: int = 0
    matches: int = 0
    used: int = 0
    correct: int = 0
    withheld: int = 0

    def __post_init__(self) -> None:
        if (
            any(type(v) is not int for v in self.values())
            or not 0 <= self.seen <= LIMIT
            or not 0 <= self.hits <= self.seen
            or not 0 <= self.faults <= self.seen
            or not 0 <= self.changes <= self.seen
            or self.checks != max(0, self.changes - 2)
            or not 0 <= self.matches <= self.checks
            or not 0 <= self.correct <= self.used <= self.seen
            or self.correct > self.hits
            or not 0 <= self.withheld <= self.seen - self.used
        ):
            raise ValueError("inconsistent journey totals")

    def values(self) -> list[int]:
        return [
            self.seen,
            self.hits,
            self.faults,
            self.changes,
            self.checks,
            self.matches,
            self.used,
            self.correct,
            self.withheld,
        ]


@dataclass(frozen=True, slots=True)
class Checkpoint:
    totals: Totals = field(default_factory=Totals)
    model: Successor = field(default_factory=Successor)

    def __post_init__(self) -> None:
        if (
            self.model.method != "adaptive"
            or len(self.model.history) != min(6, self.totals.changes)
            or (not self.totals.seen and self.model != Successor())
        ):
            raise ValueError("invalid course state")

    def dump(self) -> list[Any]:
        return [self.totals.values(), self.model.pack().hex()]

    @classmethod
    def read(cls, row: object) -> Checkpoint:
        if (
            type(row) is not list
            or len(row) != 2
            or type(row[0]) is not list
            or len(row[0]) != 9
            or not isinstance(row[1], str)
            or len(row[1]) > 1598
        ):
            raise ValueError("invalid course checkpoint")
        return cls(Totals(*row[0]), Successor.unpack(bytes.fromhex(row[1])))


class Result(NamedTuple):
    after: Checkpoint
    review: dict[str, Any]


def attempt(prior: Checkpoint, focus: int = 0) -> Result:
    if type(focus) is not int or not 0 <= focus <= len(LINKS):
        raise ValueError("invalid link request")
    counts = prior.totals
    actor = prior.model
    batch = options(counts.seen)
    wanted: Words = LINKS[focus - 1] if focus else ()
    question = choose(actor, tuple(item.message.words for item in batch), wanted)
    prompt, place = batch[question.position]
    trial = Simulator(place)
    preferred = actor.choose()
    run = walk(prompt.words, trial.view(), trial.step, preferred.model)
    lesson = run.lesson()
    corrupt = lesson is not None and faulty(counts.seen)
    if lesson is not None and corrupt:
        lesson = replace(lesson, success=not lesson.success)
    following = actor.observe(lesson)
    # The following checks belong to the evaluator, never to the decision.
    changed = following.history != actor.history
    guess = actor.prediction()
    checked = guess is not None and changed
    agrees = guess == following.history[-1] if checked else None
    used = preferred.source == "prediction"
    hit = run.outcome == "hit"
    totals = Totals(
        counts.seen + 1,
        counts.hits + hit,
        counts.faults + corrupt,
        counts.changes + changed,
        counts.checks + checked,
        counts.matches + (agrees is True),
        counts.used + used,
        counts.correct + (used and hit),
        counts.withheld + preferred.withheld,
    )
    info = dict(
        hypotheses=actor.state.worlds.bit_count(),
        selected=list(run.selected),
        frames=trial.history,
        scans=run.scans,
        outcome=run.outcome,
        compatible=run.worlds,
        support=run.support,
        options=run.options,
    )
    viewed = trial.seen
    review = dict(
        number=totals.seen,
        words=prompt.prompt(),
        focus=focus,
        trial=info,
        doors=[[cell(x, y), v] for x, y, v in place.doors if cell(x, y) in viewed],
        first=trial.history[0],
        choice=question._asdict(),
        candidates=[item.message.prompt() for item in batch],
        source=preferred.source,
        withheld=preferred.withheld,
        reported=lesson.success if lesson else None,
        changed=changed,
        agrees=agrees,
        score=following.score,
        near=following.near.bit_count(),
        remaining=following.state.worlds.bit_count(),
        link=prompt.mode - 1,
    )
    return Result(Checkpoint(totals, following), review)


class Record(NamedTuple):
    before: Checkpoint
    focus: int
    review: dict[str, Any]


@dataclass(slots=True)
class Journey:
    current: Checkpoint = field(default_factory=Checkpoint)
    last: deque[Record] = field(default_factory=lambda: deque(maxlen=WINDOW))

    def explore(self, goal: str, *, link: int | None = None, limit: int = BUDGET) -> int:
        if (
            goal not in GOALS
            or type(limit) is not int
            or not 1 <= limit <= BUDGET
            or (
                link is not None
                and (type(link) is not int or not 0 <= link < len(LINKS) or goal != "learn")
            )
        ):
            raise ValueError("invalid exploration")
        before = self.current.totals.seen
        for _ in range(min(limit, LIMIT - before)):
            if link is not None and self.current.model.orientation(LINKS[link]) is not None:
                break
            focus = 0 if link is None else link + 1
            after, review = attempt(self.current, focus)
            self.last.append(Record(self.current, focus, review))
            self.current = after
            if (
                goal == "one"
                or (goal == "learn" and link is None and review["changed"])
                or (goal == "forecast" and (review["source"] == "prediction" or review["withheld"]))
            ):
                break
        return self.current.totals.seen - before

    def save(self) -> dict[str, Any]:
        origin = self.last[0].before if self.last else self.current
        return dict(
            version=1, anchor=origin.dump(), goals=[x.focus for x in self.last], end=self.current.dump()
        )

    @classmethod
    def load(cls, doc: object) -> Journey:
        if (
            type(doc) is not dict
            or set(doc) != {"version", "anchor", "goals", "end"}
            or type(doc["version"]) is not int
            or doc["version"] != 1
        ):
            raise ValueError("invalid journey")
        goals = doc["goals"]
        initial = Checkpoint.read(doc["anchor"])
        end = Checkpoint.read(doc["end"])
        if (
            type(goals) is not list
            or len(goals) != min(end.totals.seen, WINDOW)
            or initial.totals.seen + len(goals) != end.totals.seen
        ):
            raise ValueError("incomplete journey")
        result = cls(initial)
        for focus in goals:
            after, review = attempt(result.current, focus)
            result.last.append(Record(result.current, focus, review))
            result.current = after
        if result.current != end or result.save() != doc:
            raise ValueError("inconsistent journey")
        return result

    def describe(self) -> dict[str, Any]:
        model = self.current.model
        newest = self.last[-1].review if self.last else None
        if newest:
            panel = {k: newest[k] for k in ("words", "doors", "first", "trial")}
        else:
            batch = options(0)
            question = choose(model, tuple(x.message.words for x in batch))
            prompt, place = batch[question.position]
            trial = Simulator(place)
            trial.view()
            panel = dict(
                words=prompt.prompt(),
                doors=[[cell(x, y), v] for x, y, v in place.doors if cell(x, y) in trial.seen],
                first=trial.history[0],
                trial=None,
            )
        panel["links"] = [
            dict(
                text=name, reverse=model.orientation(tokens), current=bool(newest and newest["link"] == i)
            )
            for i, (name, tokens) in enumerate(zip(LABELS, LINKS, strict=True))
        ]
        panel["colors"] = []
        beliefs = replace(model.state, worlds=model.state.worlds | model.near)
        for i, word in enumerate(PALETTE):
            if word not in beliefs.names:
                continue
            args = Room((1, 1, 0), (), 0, i, 0).words
            values = [v[0] for v, mask in beliefs.masks(args, tuple(range(6))).items() if mask]
            panel["colors"].append(dict(name=HUES[i], options=values))
        panel.update(
            learned=self.current.totals.seen,
            remaining=model.state.worlds.bit_count(),
            near=model.near.bit_count(),
            saved=len(model.pack()) if newest else 0,
            score=model.score,
            totals=asdict(self.current.totals),
            limit=LIMIT,
            budget=BUDGET,
            sizes=[
                self.last[0].before.model.state.worlds.bit_count()
                if newest
                else model.state.worlds.bit_count(),
                *(r.review["remaining"] for r in self.last),
            ],
            past=[r.review for r in self.last],
        )
        return panel
