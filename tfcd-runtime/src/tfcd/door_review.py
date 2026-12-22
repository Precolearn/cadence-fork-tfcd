"""Collect fresh, goal-directed evidence near one checkpoint in the local course."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from functools import lru_cache
from typing import Any, NamedTuple

from .door_course import LINKS, Simulator
from .door_walk import walk
from .door_words import Lexicon, Words, _masks
from .journey import LIMIT as MAX_TRIALS
from .journey import options
from .reassess import CHANGE, Review
from .reconfirm import LIMIT, Inquiry


class Result(NamedTuple):
    words: str
    choice: int
    picked: bool
    actions: int
    actual: bool
    reported: bool | None
    remaining: int


class Balance(NamedTuple):
    forward: int
    backward: int
    fixed: int
    guess: bool | None


def balance(chart: Lexicon, wanted: Words, fixed: int) -> Balance:
    # An unobserved link is still free in both directions.
    count = chart.worlds.bit_count()
    reverse = (
        (chart.worlds & _masks()[1][chart.links.index(wanted)]).bit_count()
        if wanted in chart.links
        else count // 2
    )
    guess = replace(chart, worlds=fixed).orientation(wanted)
    return Balance(count - reverse, reverse, fixed.bit_count(), guess)


class Inspection(NamedTuple):
    at: int
    link: int
    direction: bool | None
    steps: tuple[Result, ...]
    changed_at: int | None = None
    history: tuple[Balance, ...] = ()
    dwell: int | None = None

    def orientation(self, link: Words) -> bool | None:
        return self.direction if link == LINKS[self.link] else None

    def token(self) -> str:
        # Preserve the v1 tuple exactly for existing journals.
        payload = self[:4] if self.changed_at is None else self
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()

    def describe(self, prior: bool | None) -> dict[str, Any]:
        result: dict[str, Any] = dict(
            at=self.at,
            link=self.link,
            prior=prior,
            direction=self.direction,
            limit=LIMIT,
            steps=[s._asdict() for s in self.steps],
        )
        if self.changed_at is not None:
            result.update(
                changed_at=self.changed_at,
                horizon=CHANGE,
                history=[s._asdict() for s in self.history],
                dwell=self.dwell,
            )
        return result


@lru_cache(maxsize=16, typed=True)
def inspect_order(at: int, link: int, *, advanced: bool = False) -> Inspection:
    if (
        type(advanced) is not bool
        or type(at) is not int
        or not 0 <= at < MAX_TRIALS
        or type(link) is not int
        or not 0 <= link < len(LINKS)
    ):
        raise ValueError("invalid point for order review")
    actor: Inquiry | Review = Review("turn") if advanced else Inquiry("focus")
    changed_at = (0, 1, 4, CHANGE)[(at // 8 + 2 + link) % 4] if advanced else None
    history = []
    wanted = LINKS[link]
    steps = []
    # Only the simulator has the fault schedule and the unaltered outcome.
    start = (7 * at + 3 * link) % 8
    failures = set(range(start, start + at % 4))
    if advanced:
        failures = {start + j for j in (0, 1, 2, 5, 6, 7)}
    for i in range(LIMIT):
        batch = options(at, review=LIMIT - i - 1 if advanced else i)
        pos = actor.pick(tuple(x.message.words for x in batch), wanted)
        prompt, room = batch[pos]
        # Finish at the current course direction. Neither the learner nor
        # the prompt selector receives a change or corruption indicator.
        if changed_at is not None and i < changed_at and room.mode:
            room = room._replace(mode=3 - room.mode)
        trial = Simulator(room)
        run = walk(prompt.words, trial.view(), trial.step, actor.plan)
        lesson = run.lesson()
        if lesson is not None and i in failures:
            lesson = replace(lesson, success=not lesson.success)
        actor = actor.observe(lesson)
        if isinstance(actor, Review):
            history.append(balance(actor.plan, wanted, actor.track.state.fixed.possible))
        steps.append(
            Result(
                prompt.prompt(),
                pos + 1,
                prompt.mode == link + 1,
                len(run.actions),
                run.outcome == "hit",
                lesson.success if lesson is not None else None,
                actor.available.bit_count(),
            )
        )
        if not actor.available or actor.orientation(wanted) is not None:
            break
    direction = actor.orientation(wanted)
    dwell = actor.track.dwell(wanted) if isinstance(actor, Review) and direction is not None else None
    return Inspection(at, link, direction, tuple(steps), changed_at, tuple(history), dwell)
