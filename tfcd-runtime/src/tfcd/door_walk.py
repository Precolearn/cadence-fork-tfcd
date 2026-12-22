"""Plan within the surveyed floor, from relative views only."""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from .door_words import Lesson, Lexicon, Order, Words, infer

Cell = tuple[int, int]
Pose = tuple[int, int, int]
Plan = tuple[int, ...]
View = bytes
Step = Callable[[int], tuple[View, bool, bool]]
LEFT, RIGHT, FORWARD, TOGGLE = 0, 1, 2, 5
STEPS = 64
DIR = ((0, -1), (1, 0), (0, 1), (-1, 0))
ORIGIN = (0, 0, 0)


def front(pose: Pose) -> Cell:
    x, y, h = pose
    dx, dy = DIR[h]
    return x + dx, y + dy


def move(pose: Pose, action: int) -> Pose:
    x, y, h = pose
    if action == FORWARD:
        return (*front(pose), h)
    if action == RIGHT:
        return x, y, (h + 1) % 4
    if action == LEFT:
        return x, y, (h - 1) % 4
    raise ValueError("can only turn or move")


@dataclass
class Atlas:
    pose: Pose = ORIGIN
    floor: set[Cell] = field(default_factory=set)
    doors: dict[int, Cell] = field(default_factory=dict)

    def see(self, image: View) -> None:
        """Unseen=0, free=1, blocked=2, 3..8 closed, 9..14 open. x-major order."""
        if len(image) != 49 or image[27] != 1 or max(image) > 14:
            raise ValueError("need a local view with the observer on free ground")
        x, y, h = self.pose
        fx, fy = DIR[h]
        rx, ry = DIR[(h + 1) % 4]
        for i, v in enumerate(image):
            if v in (0, 2):
                continue
            across, ahead = i // 7 - 3, 6 - i % 7
            pt = x + across * rx + ahead * fx, y + across * ry + ahead * fy
            if v == 1:
                self.floor.add(pt)
            elif v < 9 and self.doors.setdefault(v - 3, pt) != pt:
                raise ValueError("more than one door has the same marker")

    def paths(self, start: Pose) -> dict[int, tuple[Plan, Pose]]:
        goals = {pt: code for code, pt in self.doors.items()}
        q = deque([(start, ())])  # type: deque[tuple[Pose, Plan]]
        reached = {start}
        result: dict[int, tuple[Plan, Pose]] = {}
        while q:
            pose, steps = q.popleft()
            at = front(pose)
            if at in goals:
                result[goals[at]] = (*steps, TOGGLE), pose
                if len(result) == len(goals):
                    break
            for op in (FORWARD, LEFT, RIGHT):
                nxt = move(pose, op)
                if nxt not in reached and nxt[:2] in self.floor:
                    q.append((nxt, (*steps, op)))
                    reached.add(nxt)
        return result

    def choose(self, candidates: dict[Order, int]) -> tuple[Order, Plan]:
        """Maximize evidence support, then prefer fewer actions and physical order."""
        if not candidates:
            return (), ()
        priority = max(candidates.values())
        base = self.paths(self.pose)
        from_door: dict[int, dict[int, tuple[Plan, Pose]]] = {}
        possible: list[tuple[Plan, Order]] = []
        for order, score in candidates.items():
            if score != priority or order[0] not in base:
                continue
            a = order[0]
            plan, second = base[a]
            if len(order) > 1:
                if a not in from_door:
                    from_door[a] = self.paths(second)
                b = order[1]
                if b not in from_door[a]:
                    continue
                plan += from_door[a][b][0]
            possible.append((plan, order))
        if not possible:
            return (), ()
        plan, order = min(possible, key=lambda item: (len(item[0]), item[0]))
        return order, plan


@dataclass(frozen=True, slots=True)
class Trial:
    words: Words
    visible: Order
    scans: int
    worlds: int
    support: int
    options: int
    selected: Order
    actions: Plan
    toggled: Order
    outcome: str

    def lesson(self) -> Lesson | None:
        if self.outcome not in ("hit", "miss") or self.selected != self.toggled:
            return None
        return Lesson(self.words, self.visible, self.scans == 3, self.selected, self.outcome == "hit")


def walk(
    words: Words,
    first: View,
    step: Step,
    lex: Lexicon,
    *,
    survey: bool = False,
    literal: bool = False,
    recall: Order | None = None,
) -> Trial:
    """Stop surveying early only for a known plan with a route through seen floor.

    recall=None selects the learner, () is the exact-sentence baseline on a miss.
    No action uses reward until the one permitted plan is finished.
    """
    count = 2 if len(words) > 6 else 1
    infer(words)
    atlas = Atlas()
    actions: list[int] = []
    used: list[int] = []
    view = first
    best = 0
    options = 0
    support = 0
    selected: Order = ()
    visible: Order = ()
    scans = 0

    def finish(outcome: str) -> Trial:
        return Trial(
            words, visible, scans, support, best, options, selected, tuple(actions), tuple(used), outcome
        )

    while True:
        atlas.see(view)
        visible = tuple(atlas.doors)
        if recall is None:
            masks = lex.masks(words, visible, literal=literal)
            scores = {p: m.bit_count() for p, m in masks.items()}
            certain = max(scores.values(), default=0) == lex.worlds.bit_count() != 0
        else:
            scores = {p: int(p == recall) for p in itertools.permutations(visible, count)}
            certain = recall in scores
        support = sum(scores.values())
        options = sum(v > 0 for v in scores.values())
        best = max(scores.values(), default=0)
        if scans == 3 or (certain and not survey):
            selected, path = atlas.choose(scores)
            if path:
                break
            if scans == 3:
                return finish("unseen" if len(visible) < count else "unreachable")
        actions.append(RIGHT)
        atlas.pose = move(atlas.pose, RIGHT)
        view, _, done = step(RIGHT)
        scans += 1
        if done:
            return finish("interrupted")
    if len(actions) + len(path) > STEPS:
        return finish("budget")
    for op in path:
        if op == TOGGLE:
            target = selected[len(used)]
            if view[26] != 3 + target or front(atlas.pose) != atlas.doors[target]:
                return finish("obstructed")
        else:
            if op == FORWARD and view[26] != 1:
                return finish("obstructed")
            atlas.pose = move(atlas.pose, op)
        actions.append(op)
        view, reward, done = step(op)
        if op == TOGGLE:
            if view[26] != 9 + target:
                return finish("obstructed")
            used.append(target)
        if done or reward:
            if len(used) != count:
                return finish("early")
            return finish("hit" if reward else "miss")
    return finish("miss")
