"""Small, opt-in synthetic teacher. The string learner only sees requested, completed paths."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import permutations

from .ask_phrase import questions
from .constructions import Syntax

TARGET = "飛魚接流星兩次"
NAMES = ("飛魚", "流星", "小舟", "落雨")


def prompts() -> Iterator[str]:
    """List questions without constructing any teacher actions."""
    yield from NAMES
    for a in NAMES:
        for word in ("兩次", "三次"):
            yield a + word
    for i, j in permutations(NAMES, 2):
        yield i + "接" + j
        yield i + "之前先" + j
        for ending in ("兩次", "三次"):
            if i + "接" + j + ending != TARGET:
                yield i + "接" + j + ending
            yield i + "之前先" + j + ending


def choose(g: Syntax) -> str | None:
    pool = [tuple(k) for k in prompts()]
    pool = [q for q in pool if not g.interpret(q).output]
    result = questions(g, pool)
    return "".join(result[0]) if result else None


def demonstrate(text: str) -> str:
    if text not in prompts():
        raise ValueError("no prepared demonstration")
    actions = dict(zip(NAMES, "右上左下", strict=True))
    times = 2 if text.endswith("兩次") else 3 if text.endswith("三次") else 1
    plain = text if times == 1 else text[:-2]
    if "之前先" in plain:
        earlier, later = plain.split("之前先")
        return actions[later] * times + actions[earlier]
    if "接" in plain:
        a, b = plain.split("接")
        return actions[a] + actions[b] * times
    return actions[plain] * times
