"""A local exercise in learning word order without a demonstration.

The simulator owns the answer and all absolute coordinates. The agent receives
only token IDs, relative observations and the result of a single attempted plan.
These generated practice rooms are separate from the external evaluation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, NamedTuple

from .door_walk import DIR, FORWARD, LEFT, RIGHT, TOGGLE, Pose, Trial, front, move, walk
from .door_words import Lexicon, Order, Words, infer

LESSONS = 64
PRACTICE = 24
HUES = ("red", "blue", "yellow", "green", "purple", "grey")
PALETTE = (17, 103, 5, 228, 81, 66)
LEFT_TO_RIGHT = (171, 45)
RIGHT_TO_LEFT = (143, 20)
LINKS = (LEFT_TO_RIGHT, RIGHT_TO_LEFT)
LABELS = ("then", "after you")


def _clause(x: int) -> Words:
    return (193, 131, PALETTE[x], 92)


class Room(NamedTuple):
    start: Pose
    doors: tuple[tuple[int, int, int], ...]
    mode: int
    first: int
    second: int

    @property
    def target(self) -> Order:
        if self.mode == 0:
            return (self.first,)
        return (self.first, self.second) if self.mode == 1 else (self.second, self.first)

    @property
    def words(self) -> Words:
        one = _clause(self.first)
        if self.mode == 0:
            return one
        return (*one, *LINKS[self.mode - 1], *_clause(self.second))

    def prompt(self) -> str:
        one = "open the " + HUES[self.first] + " door"
        if not self.mode:
            return one
        join = ", then " if self.mode == 1 else " after you "
        return one + join + "open the " + HUES[self.second] + " door"


def room(number: int) -> Room:
    """A deterministic, versioned generator with no external dataset or model."""
    if type(number) is not int or not 0 <= number < LESSONS + PRACTICE:
        raise ValueError("invalid room")
    seed = hashlib.sha256(b"tfcd.room.v1/" + bytes((number,))).digest()
    colors = sorted(range(6), key=lambda i: seed[i])[:4]
    walls = ((1 + seed[6] % 4, 0), (5, 1 + seed[7] % 4), (1 + seed[8] % 4, 5), (0, 1 + seed[9] % 4))
    gates = tuple((x, y, v) for (x, y), v in zip(walls, colors, strict=True))
    start = 1 + seed[10] % 4, 1 + seed[11] % 4, seed[12] % 4
    pair = sorted(range(4), key=lambda i: seed[13 + i])
    mode = seed[17] % 3 if number < LESSONS else 1 + (number - LESSONS) % 2
    return Room(start, gates, mode, colors[pair[0]], colors[pair[1]])


def cell(x: int, y: int) -> int:
    return 6 * y + x


@dataclass
class Simulator:
    scene: Room
    pose: Pose = field(init=False)
    opened: list[int] = field(default_factory=list)
    # Kept for the viewer only. Do not pass a history or world map to the agent.
    history: list[dict[str, Any]] = field(default_factory=list)
    seen: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.pose = self.scene.start

    def view(self, action: int = -1) -> bytes:
        cells = bytearray(49)
        x, y, h = self.pose
        fx, fy = DIR[h]
        rx, ry = DIR[(h + 1) % 4]
        doors = {(i, j): code for i, j, code in self.scene.doors}
        for n in range(49):
            across, ahead = n // 7 - 3, 6 - n % 7
            a, b = x + across * rx + ahead * fx, y + across * ry + ahead * fy
            if not (0 <= a < 6 and 0 <= b < 6):
                continue
            self.seen.add(cell(a, b))
            if (a, b) in doors:
                code = doors[a, b]
                cells[n] = (9 if code in self.opened else 3) + code
            else:
                cells[n] = 1 if 1 <= a <= 4 and 1 <= b <= 4 else 2
        self.history.append(
            dict(
                at=cell(x, y),
                face=(h + 3) % 4,
                action=action,
                seen=sorted(self.seen),
                opened=list(self.opened),
            )
        )
        return bytes(cells)

    def step(self, action: int) -> tuple[bytes, bool, bool]:
        if action in (LEFT, RIGHT, FORWARD):
            new = move(self.pose, action)
            if 1 <= new[0] <= 4 and 1 <= new[1] <= 4:
                self.pose = new
        elif action == TOGGLE:
            p = front(self.pose)
            for x, y, code in self.scene.doors:
                if (x, y) == p and code not in self.opened:
                    self.opened.append(code)
                    break
        else:
            raise ValueError("invalid action")
        done = len(self.opened) >= len(self.scene.target)
        return self.view(action), done and tuple(self.opened) == self.scene.target, done


class Attempt(NamedTuple):
    trial: Trial
    frames: list[dict[str, Any]]


def perform(scene: Room, model: Lexicon) -> Attempt:
    space = Simulator(scene)
    t = walk(scene.words, space.view(), space.step, model)
    return Attempt(t, space.history)


class Progress(NamedTuple):
    model: Lexicon
    hits: int
    sizes: tuple[int, ...]


@lru_cache(maxsize=LESSONS + 1)
def course(n: int) -> Progress:
    if type(n) is not int or not 0 <= n <= LESSONS:
        raise ValueError("invalid number of room lessons")
    if not n:
        empty = Lexicon()
        return Progress(empty, 0, (empty.worlds.bit_count(),))
    previous = course(n - 1)
    trial = perform(room(n - 1), previous.model).trial
    lesson = trial.lesson()
    if not lesson:
        raise ValueError("course contains an unfinished attempt")
    model = previous.model.revise(lesson)
    if not model.worlds:
        raise ValueError("inconsistent training record")
    return Progress(
        model, previous.hits + int(lesson.success), (*previous.sizes, model.worlds.bit_count())
    )


def describe(n: int, exercise: int | None = None) -> dict[str, Any]:
    current = course(n)
    # Never run the next training trial until asked. Replay the previous
    # attempt with its prior, or use a frozen model on a distinct practice room.
    if exercise is not None:
        if type(exercise) is not int or not 0 <= exercise < PRACTICE:
            raise ValueError("unexpected door exercise")
        item = room(LESSONS + exercise)
        prior = current.model
    else:
        item = room(max(0, n - 1))
        prior = course(max(0, n - 1)).model
    report = None
    if n or exercise is not None:
        t, frames = perform(item, prior)
        report = dict(
            outcome=t.outcome,
            selected=list(t.selected),
            frames=frames,
            scans=t.scans,
            hypotheses=prior.worlds.bit_count(),
            compatible=t.worlds,
            support=t.support,
            options=t.options,
        )
    else:
        initial = Simulator(item)
        initial.view()
        frames = initial.history
    # Reveal only doors seen during this attempt, with first visibility in
    # each frame supplied separately to the playback component.
    viewed = set(frames[-1]["seen"])
    identified = []
    for code, name in enumerate(HUES):
        word = PALETTE[code]
        if word not in current.model.names:
            continue
        options = [
            v[0] for v, mask in current.model.masks(_clause(code), tuple(range(6))).items() if mask
        ]
        identified.append(dict(name=name, options=options))
    shape = infer(item.words)
    link = shape.parse(item.words)[1] if shape else ()
    return dict(
        learned=n,
        hits=current.hits,
        limit=LESSONS,
        practice=exercise,
        count=PRACTICE,
        words=item.prompt(),
        first=frames[0],
        trial=report,
        available=room(n).prompt() if n < LESSONS else None,
        doors=[[cell(a, b), c] for a, b, c in item.doors if cell(a, b) in viewed],
        links=[
            dict(text=k, reverse=current.model.orientation(v), current=link == v)
            for k, v in zip(LABELS, LINKS, strict=True)
        ],
        colors=identified,
        remaining=current.model.worlds.bit_count(),
        sizes=list(current.sizes),
        saved=len(current.model.pack()) if n else 0,
    )
