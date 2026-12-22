"""Select an unlabeled sound by ambiguity and novelty. No raw audio is retained."""

from __future__ import annotations

import numpy as np

from .acoustic import Guess, Sounds, distances


def repeated(a: Guess, b: Guess) -> Guess:
    if a.first is not None and a.first == b.first:
        if a.word:
            return a
        if b.word:
            return b
    return Guess(None, max(a.cost, b.cost), None, min(a.limit, b.limit))


class Practice:
    """An ephemeral pool and distance cache. Caller stores only actual demonstrations."""

    def __init__(self, initial: Sounds, pool: tuple[bytes, ...]):
        if not 1 <= len(pool) <= 200:
            raise ValueError("sound request budget")
        self.clips = pool
        known = tuple(dict.fromkeys(initial.bank))
        full = known + pool
        self.offset = len(known)
        self.ids = {v: i for i, v in enumerate(full)}
        if len(full) != len(self.ids):
            raise ValueError("duplicate clip in request")
        self.matrix = np.hstack(
            [distances(pool, full[j : j + 80]) for j in range(0, len(full), 80)]
        ).astype(float)

    def ask(self, book: Sounds, previous: tuple[int, ...] = ()) -> int:
        if len(set(previous)) != len(previous) or any(
            type(i) is not int or not 0 <= i < len(self.clips) for i in previous
        ):
            raise ValueError("invalid sound question history")
        left = [i for i in range(len(self.clips)) if i not in previous]
        if not left:
            raise ValueError("no sounds left")
        if not book.items:
            return left[0]
        if any(z not in self.ids for z in book.bank):
            raise ValueError("changed memory pool")
        buckets = [[self.ids[z] for k, z in book.items if k == w] for w in book.words]
        costs = np.stack([self.matrix[:, s].min(axis=1) for s in buckets], axis=1)
        if len(buckets) == 1:
            return left[int(np.argmax(costs[left, 0]))]
        nearest = np.partition(costs, 1, axis=1)[:, :2]
        contrast = nearest[:, 0] / np.maximum(1, nearest[:, 1])
        if previous:
            gap = self.matrix[:, [self.offset + i for i in previous]].min(axis=1)
            contrast *= 0.5 + 0.5 * np.minimum(1, gap / max(1, float(np.median(nearest[left, 0]))))
        return left[int(np.argmax(contrast[left]))]


def ask_fresh(book: Sounds, clips: tuple[bytes, ...]) -> int | None:
    if not 1 <= len(clips) <= 3:
        raise ValueError("need up to three sounds")
    unique = tuple(dict.fromkeys(z for z in clips if z not in book.bank))
    if not unique:
        return None
    request = Practice(book, unique)
    return clips.index(unique[request.ask(book)])
