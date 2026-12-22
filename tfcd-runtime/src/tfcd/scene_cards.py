"""Local demonstrations and a distinct bank of practice exercises, without test data."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from typing import NamedTuple

from .artifacts import DATA
from .memory_scene import Words
from .scene_inquiry import Offer, offer
from .tiles import Sight, Tile

PIN = "332ac18092a90d7755a98bf11bb7a851b55f40d6eb309f68e6c953da374f60b3"


class Card(NamedTuple):
    number: int
    view: Sight
    demonstration: bytes


class Course(NamedTuple):
    key: str
    tokens: tuple[str, ...]
    lessons: tuple[Card, ...]
    exercises: tuple[Card, ...]
    pool: tuple[Offer, ...]
    words: Words


def card(item: list[object]) -> Card:
    number, words, origin, heading, tiles, actions = item
    if (
        type(number) is not int
        or type(origin) is not int
        or type(heading) is not int
        or not isinstance(tiles, list)
        or not isinstance(actions, list)
        or not isinstance(words, list)
    ):
        raise ValueError("bad classroom entry")
    view = Sight(tuple(words), origin, heading, tuple(Tile(*row) for row in tiles))
    view.check()
    return Card(number, view, bytes(actions))


@lru_cache(maxsize=1)
def classroom() -> Course:
    raw = (DATA / "scene_cards.json").read_bytes()
    signature = hashlib.sha256(raw).hexdigest()
    if signature != PIN:
        raise ValueError("different local classroom")
    doc = json.loads(raw)
    tokens = tuple(doc["tokens"])
    lessons = tuple(map(card, doc["lessons"]))
    exercises = tuple(map(card, doc["practice"]))
    if (
        doc["version"] != 1
        or len(lessons) != 384
        or len(exercises) != 24
        or {x.view.words for x in lessons} & {x.view.words for x in exercises}
    ):
        raise ValueError("course population changed")
    # The presentation layer uses these IDs to pose new pointing questions.
    # No token string enters the learner or question-ranking policy.
    words = Words(
        tuple(tokens.index(k) for k in ("walk", "to", "a")), tokens.index("small"), tokens.index("big")
    )
    return Course(signature, tokens, lessons, exercises, tuple(offer(c.view) for c in lessons), words)
