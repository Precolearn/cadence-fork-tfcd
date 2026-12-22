"""Pick a question from its tokens, without seeing the answer or room."""

from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

from .door_words import NAMES, Words
from .successor import Successor

MARKERS = tuple(range(NAMES))


class Question(NamedTuple):
    position: int
    separates: int
    pairs: int
    requested: bool


def choose(model: Successor, prompts: tuple[Words, ...], wanted: Words = ()) -> Question:
    """Count unordered pairs of plausible meanings that predict different openings.

    A full set of markers here is hypothetical. It does not tell us which doors
    exist. Actual success is a single bit, so this is a selection heuristic.
    """
    if not 1 <= len(prompts) <= 16:
        raise ValueError("invalid choices")
    beliefs = replace(model.state, worlds=model.state.worlds | model.near)
    n = beliefs.worlds.bit_count()
    pairs = n * (n - 1) // 2

    def evaluate(words: Words) -> tuple[int, int, int]:
        lexicon, reading = beliefs.read(words)
        if reading is None:
            return 0, 0, 0
        sought = int(bool(wanted) and reading.link >= 0 and lexicon.links[reading.link] == wanted)
        counts = beliefs.masks(words, MARKERS)
        differs = sum(c * (n - c) for mask in counts.values() if (c := mask.bit_count())) // 2
        return sought, differs, 1

    ratings = [evaluate(words) for words in prompts]
    best = max(range(len(prompts)), key=ratings.__getitem__)
    sought, separates, _ = ratings[best]
    return Question(best, separates, pairs, bool(sought))
