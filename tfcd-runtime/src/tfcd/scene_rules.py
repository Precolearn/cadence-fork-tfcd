"""Learn a visual vocabulary and reusable motion programs from trajectories.

A LessonBook accumulates positive and negative evidence online. It needs
neither a target label, a sentence tree, nor human-readable token strings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

from .action_trace import ALL_CONTACTS, ALL_ROUTES, Showing, parse, route
from .motor_phrases import PLAIN, Phrase, decompose, turn_to
from .tiles import BACK, FORWARD, MAX_STEPS, STEP, UNKNOWN, Sight, Tile, clearance

MAX_LESSONS = 2**32 - 1
MAX_COST = 8
SMALLER, LARGER = -1, 1


def singleton(mask: int) -> int | None:
    return mask.bit_length() - 1 if mask.bit_count() == 1 else None


def compare(target: Tile, objects: tuple[Tile, ...]) -> int:
    """Only compare otherwise indistinguishable items for lexical evidence."""
    others = [
        obj.rank
        for obj in objects
        if obj.cell != target.cell and obj.form == target.form and obj.hue == target.hue
    ]
    if not others:
        return 0
    if target.rank < min(others):
        return SMALLER
    if target.rank > max(others):
        return LARGER
    return 0


@dataclass(slots=True)
class Clues:
    seen: int = 0
    forms: int = 7
    hues: int = 15
    ranks: list[int] = field(default_factory=lambda: [0] * 4)
    low: int = 0
    high: int = 0
    routes: int = ALL_ROUTES
    contacts: int = ALL_CONTACTS
    phrases: frozenset[Phrase] = frozenset()

    def add(self, show: Showing, order: int, patterns: frozenset[Phrase]) -> None:
        dest = show.target
        self.forms &= 1 << dest.form
        self.hues &= 1 << dest.hue
        self.ranks[dest.rank - 1] += 1
        self.low += int(order == SMALLER)
        self.high += int(order == LARGER)
        self.routes &= show.routes
        self.contacts &= show.contacts
        self.phrases = self.phrases & patterns if self.seen else patterns
        self.seen += 1

    def read(self) -> Meaning:
        # A single successful episode can exhibit a repeated motor phrase.
        # It cannot on its own tell us which visual feature was intended.
        patterns = self.phrases if PLAIN not in self.phrases else frozenset()
        if self.seen < 2:
            return Meaning(phrases=patterns)
        form = singleton(self.forms)
        hue = singleton(self.hues)
        relative = 0
        rank = None
        if form is None and hue is None:
            if self.low == self.seen:
                relative = SMALLER
            elif self.high == self.seen:
                relative = LARGER
            top = max(self.ranks)
            if relative and self.ranks.count(top) == 1:
                rank = self.ranks.index(top) + 1
        return Meaning(
            form, hue, relative, rank, singleton(self.routes), singleton(self.contacts), patterns
        )


class Meaning(NamedTuple):
    form: int | None = None
    hue: int | None = None
    relative: int = 0
    fixed: int | None = None
    path: int | None = None
    contact: int | None = None
    phrases: frozenset[Phrase] = frozenset()


@dataclass(slots=True)
class LessonBook:
    lessons: int = 0
    clues: dict[int, Clues] = field(default_factory=dict)
    costs: list[int] = field(default_factory=lambda: [0] * 4)
    paths: list[int] = field(default_factory=lambda: [0] * 4)
    reversal: int = 0

    def learn(self, view: Sight, actions: bytes) -> Showing:
        if self.lessons >= MAX_LESSONS:
            raise ValueError("lesson limit")
        view.check()
        if UNKNOWN in view.words:
            raise ValueError("missing token")
        show = parse(view, actions)
        if not show.routes or show.cost > MAX_COST:
            raise ValueError("no admissible route or force")
        patterns, reversal = decompose(show.strokes)
        order = compare(show.target, view.tiles)
        # All rejection paths precede mutation. A repeated word counts once.
        for word in dict.fromkeys(view.words):
            slot = self.clues.get(word)
            if slot is None:
                slot = self.clues[word] = Clues()
            slot.add(show, order, patterns)
        if show.cost:
            self.costs[show.target.rank - 1] |= 1 << (show.cost - 1)
        for index in range(4):
            if show.routes & (1 << index):
                self.paths[index] += 1
        self.reversal |= reversal
        self.lessons += 1
        return show

    def compile(self) -> Guide:
        highest = max(self.paths)
        best = [i for i, n in enumerate(self.paths) if n == highest]
        return Guide(
            {word: data.read() for word, data in self.clues.items()},
            tuple(x.bit_length() if x.bit_count() == 1 else None for x in self.costs),
            tuple(best),
            self.reversal,
        )


class Response(NamedTuple):
    cell: int | None
    actions: bytes | None
    status: str


def referents(view: Sight, parts: tuple[Meaning, ...], fixed: bool = False) -> tuple[Tile, ...]:
    options = view.tiles
    for p in parts:
        if p.form is not None:
            options = tuple(o for o in options if o.form == p.form)
        if p.hue is not None:
            options = tuple(o for o in options if o.hue == p.hue)
    if not options:
        return ()
    bounds = {p.relative for p in parts if p.relative}
    if len(bounds) > 1:
        return ()
    if bounds:
        if fixed:
            ranks = {p.fixed for p in parts if p.relative}
            if len(ranks) != 1 or None in ranks:
                return ()
            return tuple(o for o in options if o.rank in ranks)
        op = min if SMALLER in bounds else max
        extremum = op(o.rank for o in options)
        return tuple(o for o in options if o.rank == extremum)
    return options


@dataclass(frozen=True, slots=True)
class Guide:
    lexicon: dict[int, Meaning]
    force: tuple[int | None, ...]
    defaults: tuple[int, ...]
    reversal: int

    def describe(self, view: Sight) -> tuple[Meaning, ...]:
        if any(word not in self.lexicon for word in view.words):
            return ()
        return tuple(self.lexicon[w] for w in view.words)

    def predict(self, view: Sight, *, fixed: bool = False, basic: bool = False) -> Response:
        view.check()
        parts = self.describe(view)
        if not parts:
            return Response(None, None, "unknown")
        choices = referents(view, parts, fixed)
        if len(choices) != 1:
            return Response(None, None, "ambiguous" if choices else "no_target")
        obj = choices[0]
        contacts = {m.contact for m in parts if m.contact is not None}
        if len(contacts) != 1:
            return Response(obj.cell, None, "intent")
        motor = (STEP, FORWARD, BACK)[next(iter(contacts))]
        known = {m.path for m in parts if m.path is not None} if not basic else set()
        if len(known) > 1:
            return Response(obj.cell, None, "route")
        paths = {route(view.origin, obj.cell, z, view.side) for z in known or self.defaults}
        if len(paths) != 1:
            return Response(obj.cell, None, "route")
        pattern_choices = [m.phrases for m in parts if m.phrases] if not basic else []
        patterns = frozenset.intersection(*pattern_choices) if pattern_choices else frozenset([PLAIN])
        if not patterns:
            return Response(obj.cell, None, "manner")
        heading = view.facing
        steps = []
        for face in next(iter(paths)):
            turn = turn_to(heading, face, self.reversal)
            if turn is None:
                return Response(obj.cell, None, "turn")
            steps.append((turn, STEP))
            heading = face
        if motor != STEP and (cells := clearance(view, obj.cell, heading, motor)):
            cost = self.force[obj.rank - 1]
            if cost is None:
                return Response(obj.cell, None, "force")
            steps.extend([(b"", motor)] * (cells * cost))
        proposals = {b"".join(g.emit(turns, op) for turns, op in steps) for g in patterns}
        if len(proposals) != 1:
            return Response(obj.cell, None, "manner")
        result = next(iter(proposals))
        if not 0 < len(result) <= MAX_STEPS:
            return Response(obj.cell, None, "length")
        return Response(obj.cell, result, "plan")
