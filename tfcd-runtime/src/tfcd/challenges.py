"""Try to disprove an inferred preference using deliberately matched examples."""

from __future__ import annotations

import hashlib
import itertools
import struct
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from .comparisons import ALL, ANSWERS, N_RULES, Belief, Pair, Topic, card, description, features

EXTRA = 8


@lru_cache(maxsize=1)
def pool() -> tuple[Pair, ...]:
    """One fixed public arithmetic exercise bank. No device readings or class labels."""
    rng = np.random.default_rng(740515)
    curves = []
    for n in range(48):
        shift = int(rng.integers(-5, 6))
        scale = int(rng.integers(1, 4))
        period = int(rng.integers(3, 12))
        phase = int(rng.integers(period))
        x = np.arange(25)
        cycle = (x + phase) % period
        block = rng.integers(-3, 4, size=5).repeat(5)
        series = (
            x // period,
            cycle,
            np.minimum(cycle, period - cycle),
            (cycle == 0) * 3,
            block,
            rng.integers(-2, 3, size=25),
        )
        for y in series:
            raw = y * scale * (1 if n % 2 else -1) + shift
            curves.append(card(raw.tolist()))
    curves = list(dict.fromkeys(curves))
    profiles = [features(s) for s in curves]
    selected: dict[tuple[int, int], None] = {}
    for stat in range(N_RULES // 2):
        grouped = defaultdict(list)
        for j, row in enumerate(profiles):
            grouped[row[stat]].append(j)
        possible = [pair for group in grouped.values() for pair in itertools.combinations(group, 2)]
        if len(possible) < 16:
            raise RuntimeError("insufficient distinct ties")
        for index in rng.choice(len(possible), size=16, replace=False):
            selected[possible[index]] = None
    for _ in range(96):
        a, b = sorted(map(int, rng.choice(len(curves), size=2, replace=False)))
        selected[a, b] = None
    return tuple(Pair(curves[i], curves[j]) for i, j in selected)


TRANSFORMS = ("時間倒轉", "正負反轉", "振幅加倍", "整段平移")
PER_TRANSFORM = 24


@lru_cache(maxsize=2)
def exercises(contrast: bool = True) -> tuple[Pair, ...]:
    if not contrast:
        return pool()
    rng = np.random.default_rng(30479)
    signals = rng.integers(-9, 10, size=(PER_TRANSFORM, 25))
    extra = []
    for transformed in (signals[:, ::-1], -signals, 2 * signals, signals + 7):
        for x, y in zip(signals, transformed, strict=True):
            a, b = card(x.tolist()), card(y.tolist())
            extra.append(Pair(a, b) if rng.integers(2) else Pair(b, a))
    combined = (*pool(), *extra)
    if len({p.identity for p in combined}) != len(combined):
        raise RuntimeError("duplicate review question")
    return combined


@lru_cache(maxsize=2)
def signature(contrast: bool = False) -> str:
    return hashlib.sha256("".join(p.identity for p in exercises(contrast)).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class Doubt:
    perfect: int = ALL
    once: int = ALL
    twice: int = ALL

    def vote(self, allowed: int) -> Doubt:
        return Doubt(
            self.perfect & allowed,
            self.perfect | (self.once & allowed),
            self.once | (self.twice & allowed),
        )

    @classmethod
    def read(cls, topic: Topic) -> Doubt:
        state = cls()
        for e in topic.history:
            state = state.vote(e.allowed)
        if (state.once, state.perfect) != (topic.model.possible, topic.model.exact):
            raise ValueError("inconsistent evidence")
        return state

    @property
    def n(self) -> int:
        return self.twice.bit_count()

    def available(self, used: tuple[int, ...]) -> list[int]:
        if not self.twice or len(used) >= EXTRA:
            return []
        return [j for j in range(len(pool())) if j not in used]

    def certificate(self) -> Belief:
        return Belief(self.perfect, self.twice)


def cost(state: Doubt, masks: tuple[int, int, int]) -> tuple[int, ...]:
    rank: list[int] = []
    for previous, current in ((state.once, state.twice), (state.perfect, state.once), (0, state.perfect)):
        a, b, c = ((previous | (current & vote)).bit_count() for vote in masks)
        rank.extend((max(a, b, c), a * a + b * b + c * c))
    # Avoid an obvious near-duplicate. A putative tie is more informative with many dissenting rivals.
    rank.append(masks[0].bit_count())
    return tuple(rank)


@lru_cache(maxsize=8192)
def select(state: Doubt, used: tuple[int, ...]) -> int | None:
    ids = state.available(used)
    if not ids:
        return None
    pairs = pool()
    focus = state.perfect or state.once or state.twice
    if state.n > 1:
        separate = [
            k for k in ids if not any(state.twice & vote == state.twice for vote in pairs[k].votes)
        ]
        if separate:
            ids = separate
    ties = [k for k in ids if pairs[k].votes[0] & focus]
    return min(ties or ids, key=lambda k: cost(state, pairs[k].votes))


def transformation(index: int) -> str | None:
    base = index - len(pool())
    return None if base < 0 else TRANSFORMS[base // PER_TRANSFORM]


@lru_cache(maxsize=1024)
def contrast_question(state: Doubt, used: tuple[int, ...]) -> int | None:
    phase = len(used) - (EXTRA - 3)
    if state.n == 1 and 0 <= phase < 3:
        offset = len(pool())
        seen = {(k - offset) % PER_TRANSFORM for k in used if k >= offset}
        for step in range(len(TRANSFORMS)):
            start = offset + PER_TRANSFORM * ((phase + step) % len(TRANSFORMS))
            for i in sorted(range(PER_TRANSFORM), key=seen.__contains__):
                j = start + i
                if j not in used and not (exercises()[j].votes[0] & state.twice):
                    return j
    return select(state, used)


@dataclass(frozen=True)
class Challenge:
    state: Doubt
    chosen: tuple[int, ...] = ()
    answers: tuple[int, ...] = ()
    contrast: bool = True

    @property
    def question(self) -> int | None:
        method = contrast_question if self.contrast else select
        return method(self.state, self.chosen)

    @property
    def complete(self) -> bool:
        return self.state.n == 0 or len(self.answers) == EXTRA

    def accept(self, label: int) -> Challenge:
        i = self.question
        if i is None or type(label) is not int or not 0 <= label < len(ANSWERS):
            raise ValueError("no pending challenge or bad answer")
        return Challenge(
            self.state.vote(exercises(self.contrast)[i].votes[label]),
            (*self.chosen, i),
            (*self.answers, label),
            self.contrast,
        )

    @classmethod
    def from_topic(cls, topic: Topic, answers: tuple[int, ...], contrast: bool = True) -> Challenge:
        if not topic.history or len(answers) > EXTRA:
            raise ValueError("teach the word first")
        case = cls(Doubt.read(topic), contrast=contrast)
        for answer in answers:
            case = case.accept(answer)
        return case

    def receipt(self) -> str:
        """Changing question order, curve orientation or admissible programs must stop replay."""
        h = hashlib.sha256(b"tfcd-review-v1")
        for index, answer in zip(self.chosen, self.answers, strict=True):
            pair = exercises(self.contrast)[index]
            h.update(struct.pack("<HB50i3Q", index, answer, *pair.left, *pair.right, *pair.votes))
        h.update(struct.pack("<3Q", self.state.perfect, self.state.once, self.state.twice))
        return h.hexdigest()

    def status(self) -> dict[str, Any]:
        if not self.state.n:
            text = "所有規則都與示範有三次以上的衝突，暫停使用。"
        elif not self.complete:
            text = "正在查證。完成八題前先不使用這個詞。"
        elif self.state.n == 1:
            text = "查證後只剩一種解釋。" + description(self.state.twice.bit_length() - 1) + "。"
        else:
            text = "查證後有多個可能，必須全部同意才選。"
        return dict(
            complete=self.complete,
            count=len(self.answers),
            survivors=self.state.n,
            text=text,
            readings=[description(i) for i in self.state.certificate().rules()[:4]],
        )
