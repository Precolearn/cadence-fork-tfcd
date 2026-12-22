"""Learn grounded comparisons by asking for a discriminating pair of measured curves.

All hypotheses are integer expressions over one short trace. No user text is evaluated.
No authority follows from choosing, teaching or transferring any comparison.
"""

from __future__ import annotations

import base64
import hashlib
import itertools
import re
import struct
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

from .certificates import Array

if TYPE_CHECKING:
    from .challenges import Challenge
    from .invention import Search

Card = tuple[int, ...]
BUDGET = 16
MAX_TOPICS = 8
MIN_N = 8
MAX_N = 64
LIMIT = 1_000_000_000
REDUCTIONS = (
    "平均值",
    "最高點",
    "最低點",
    "最大最小差",
    "尾端減起點",
    "相鄰差絕對值總和",
    "最大單步變動量",
    "二階差絕對值總和",
)
REGIONS = ("整段", "前半", "後半", "後半與前半的差值")
ANSWERS = ("一樣", "左", "右")
N_RULES = len(REDUCTIONS) * len(REGIONS) * 2
ALL = (1 << N_RULES) - 1


def name(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9\u4e00-\u9fff]{1,12}", value):
        raise ValueError("expected a short comparison name")
    return value


def card(signal: object) -> Card:
    if (
        not isinstance(signal, (tuple, list))
        or not MIN_N <= len(signal) <= MAX_N
        or not all(type(x) is int and abs(x) <= LIMIT for x in signal)
    ):
        raise ValueError("expected 8 to 64 bounded integer readings")
    return tuple(signal)


def amplitude(samples: Array) -> Card:
    """Convert one three-axis 25 Hz accelerometer trace to milli-m/s² at the same clock."""
    if samples.ndim != 2 or samples.shape[1] != 3 or not np.all(np.abs(samples) <= 156):
        raise ValueError("expected calibrated accelerations")
    return card(np.rint(1000 * np.linalg.norm(samples.astype(float), axis=1)).astype(np.int64).tolist())


def reduce(x: Card) -> Card:
    d = tuple(b - a for a, b in itertools.pairwise(x))
    step = tuple(abs(s) for s in d)
    hi, lo = max(x), min(x)
    # Every compared pair and both halves have matching length. A sum ranks means exactly.
    return (
        sum(x),
        hi,
        lo,
        hi - lo,
        x[-1] - x[0],
        sum(step),
        max(step),
        sum(abs(b - a) for a, b in itertools.pairwise(d)),
    )


def features(x: Card) -> Card:
    n = len(x) // 2
    start = reduce(x[:n])
    end = reduce(x[-n:])
    return (*reduce(x), *start, *end, *(b - a for a, b in zip(start, end, strict=True)))


def description(h: int) -> str:
    if type(h) is not int or not 0 <= h < N_RULES:
        raise ValueError("unknown expression")
    layer, stat = divmod(h // 2, len(REDUCTIONS))
    part = (
        REGIONS[layer] + "的" + REDUCTIONS[stat]
        if layer < 3
        else "後半的" + REDUCTIONS[stat] + "減前半的" + REDUCTIONS[stat]
    )
    return part + ("較小" if h % 2 else "較大")


def codes(left: Card, right: Card) -> tuple[int, int, int]:
    a = b = 0
    for j, (x, y) in enumerate(zip(left, right, strict=True)):
        if x != y:
            a |= 1 << (2 * j + int(x < y))
            b |= 1 << (2 * j + int(y < x))
    return ALL ^ (a | b), a, b


def raw(x: Card) -> bytes:
    return struct.pack("<" + "i" * len(x), *x)


def unpack(value: object) -> Card:
    if not isinstance(value, str) or not 1 <= len(value) <= 344:
        raise ValueError("invalid compact curve")
    buf = base64.b64decode(value, validate=True)
    if not MIN_N * 4 <= len(buf) <= MAX_N * 4 or len(buf) % 4:
        raise ValueError("bad width")
    return card(struct.unpack("<" + "i" * (len(buf) // 4), buf))


@dataclass(frozen=True)
class Pair:
    left: Card
    right: Card

    def __post_init__(self) -> None:
        if (
            card(self.left) != self.left
            or card(self.right) != self.right
            or len(self.left) != len(self.right)
        ):
            raise ValueError("match observation lengths")

    @cached_property
    def votes(self) -> tuple[int, int, int]:
        return codes(features(self.left), features(self.right))

    @cached_property
    def identity(self) -> str:
        a, b = sorted((raw(self.left), raw(self.right)))
        return hashlib.sha256(a + b).hexdigest()

    def pack(self) -> list[str]:
        return [base64.b64encode(raw(x)).decode("ascii") for x in (self.left, self.right)]


@dataclass(frozen=True)
class Belief:
    # A bit in exact has never incurred a mismatch. Possible allows one mismatch in total.
    exact: int = ALL
    possible: int = ALL

    def update(self, agree: int) -> Belief:
        return Belief(self.exact & agree, self.exact | (self.possible & agree))

    @property
    def n(self) -> int:
        return self.possible.bit_count()

    def alternatives(self, votes: tuple[int, int, int]) -> list[int]:
        return [i for i, mask in enumerate(votes) if mask & self.possible]

    def prefer(self, votes: tuple[int, int, int]) -> tuple[int, ...]:
        # Minimize worst-case ambiguity. Break ties by squared sizes, including zero-error fits.
        current = [(self.exact | (self.possible & m)).bit_count() for m in votes]
        strict = [(self.exact & m).bit_count() for m in votes]
        return max(current), sum(n * n for n in current), max(strict), sum(n * n for n in strict)

    def rules(self) -> list[int]:
        return [i for i in range(N_RULES) if (self.possible >> i) & 1]


@dataclass(frozen=True)
class Entry:
    pair: Pair
    answer: int

    def __post_init__(self) -> None:
        if type(self.answer) is not int or not 0 <= self.answer < 3:
            raise ValueError("invalid comparison")

    @property
    def allowed(self) -> int:
        return self.pair.votes[self.answer]


@dataclass(frozen=True)
class Topic:
    history: tuple[Entry, ...] = ()

    @cached_property
    def model(self) -> Belief:
        state = Belief()
        seen = set()
        if len(self.history) > BUDGET:
            raise ValueError("comparison budget")
        for item in self.history:
            if item.pair.identity in seen or item.pair.left == item.pair.right or state.n == 0:
                raise ValueError("duplicate or redundant comparison")
            seen.add(item.pair.identity)
            state = state.update(item.allowed)
        return state

    def taught(self, pair: Pair, answer: int) -> Topic:
        topic = Topic((*self.history, Entry(pair, answer)))
        _ = topic.model
        return topic

    def status(self) -> dict[str, Any]:
        model = self.model
        all_rules = model.rules()
        data = dict(
            count=len(self.history),
            survivors=model.n,
            perfect=model.exact.bit_count(),
            readings=[description(i) for i in all_rules[:4]],
            can_ask=model.n > 1 and len(self.history) < BUDGET,
        )
        unusual = [
            i + 1 for i, r in enumerate(self.history) if model.n and not r.allowed & model.possible
        ]
        if not self.history:
            text = "還沒聽過這個詞。"
        elif not model.n:
            text = "這組回答無法用現有規則解釋，已暫停使用這個詞。"
        elif model.n == 1:
            text = "目前只剩一種解釋。" + description(all_rules[0]) + "。"
        elif len(self.history) == BUDGET:
            text = "已達回答上限，還有多種解釋。"
        else:
            text = f"仍有 {model.n} 種解釋，先用例子分辨。"
        return dict(data, disputed=unusual, text=text)


@dataclass(frozen=True)
class Pick:
    i: int
    j: int
    pair: Pair

    def show(self, model: Belief) -> dict[str, Any]:
        votes = self.pair.votes
        counts = [(model.possible & mask).bit_count() for mask in votes]
        return dict(
            i=self.i,
            j=self.j,
            identity=self.pair.identity,
            split=counts,
            after=[model.update(mask).n for mask in votes],
        )


class Deck:
    def __init__(self, values: Sequence[Card]):
        if not 2 <= len(values) <= 32:
            raise ValueError("expected a small hand of curves")
        items = tuple(card(c) for c in values)
        if len({len(v) for v in items}) != 1:
            raise ValueError("curves must have matching lengths")
        self.picks = tuple(
            Pick(i, j, Pair(items[i], items[j]))
            for i, j in itertools.combinations(range(len(items)), 2)
            if items[i] != items[j]
        )

    def select(self, state: Belief, seen: set[str]) -> Pick | None:
        if state.n <= 1 or len(seen) >= BUDGET:
            return None
        available = (
            p
            for p in self.picks
            if p.pair.identity not in seen and len(state.alternatives(p.pair.votes)) >= 2
        )
        return min(available, key=lambda p: state.prefer(p.pair.votes), default=None)

    def question(self, topic: Topic) -> Pick | None:
        return self.select(topic.model, {row.pair.identity for row in topic.history})


@dataclass(frozen=True)
class Comparisons:
    items: dict[str, Topic] = field(default_factory=dict)
    checks: dict[str, tuple[int, ...]] = field(default_factory=dict)
    contrast: bool = True
    extensions: dict[str, tuple[int, ...]] = field(default_factory=dict)
    policy: int = 3

    @cached_property
    def searches(self) -> dict[str, Search]:
        from .invention import Search

        return {
            w: Search.replay(self.topic(w), self.verified.get(w), a, self.policy)
            for w, a in self.extensions.items()
        }

    def propose(self, word: str) -> Search:
        from .invention import Search

        if word in self.extensions:
            return self.searches[word]
        return Search.begin(self.topic(word), self.verified.get(word), self.policy)

    def extend(self, word: str, answer: int) -> Comparisons:
        trial = self.propose(word).accept(answer)
        return replace(self, extensions={**self.extensions, word: trial.answers})

    @cached_property
    def verified(self) -> dict[str, Challenge]:
        from .challenges import Challenge

        return {w: Challenge.from_topic(self.topic(w), a, self.contrast) for w, a in self.checks.items()}

    def check(self, word: str, answer: int) -> Comparisons:
        from .challenges import Challenge

        if word in self.extensions:
            raise ValueError("composition already started")
        current = self.verified.get(word)
        if current is None:
            current = Challenge.from_topic(self.topic(word), (), self.contrast)
        review = current.accept(answer)
        return replace(self, checks={**self.checks, word: review.answers})

    def status(self, word: str) -> dict[str, Any]:
        data = self.topic(word).status()
        if word in self.checks:
            review = self.verified[word].status()
            data.update(
                checks=review["count"],
                complete=review["complete"],
                survivors=review["survivors"],
                perfect=self.verified[word].state.perfect.bit_count(),
                disputed=[],
                readings=review["readings"],
                text=review["text"],
                can_ask=not review["complete"],
            )
        if word in self.extensions:
            data.update(self.searches[word].status())
        return data

    def topic(self, word: str) -> Topic:
        return self.items.get(name(word), Topic())

    def learn(self, word: str, pair: Pair, answer: int) -> Comparisons:
        if word in self.checks or word in self.extensions:
            raise ValueError("review already started")
        if word not in self.items and len(self.items) >= MAX_TOPICS:
            raise ValueError("comparison vocabulary full")
        new = self.topic(word).taught(pair, answer)
        return replace(self, items={**self.items, word: new})

    def undo(self, word: str) -> Comparisons:
        if word in self.extensions:
            rows = self.extensions.copy()
            if len(rows[word]) == 1:
                del rows[word]
            else:
                rows[word] = rows[word][:-1]
            return replace(self, extensions=rows)
        if word in self.checks:
            remaining = self.checks.copy()
            if len(remaining[word]) == 1:
                del remaining[word]
            else:
                remaining[word] = remaining[word][:-1]
            return replace(self, checks=remaining, contrast=self.contrast if remaining else True)
        history = self.topic(word).history
        if not history:
            raise ValueError("no comparison to retract")
        rest = self.items.copy()
        if len(history) == 1:
            del rest[word]
        else:
            rest[word] = Topic(history[:-1])
        return replace(self, items=rest)

    def compare(self, words: Sequence[str], pair: Pair) -> dict[str, Any]:
        if (
            not isinstance(words, (tuple, list))
            or not 1 <= len(words) <= 3
            or len({name(w) for w in words}) != len(words)
        ):
            raise ValueError("expected 1 to 3 distinct comparison words")
        evidence: list[dict[str, Any]] = []
        outcomes = {0}
        for w in words:
            topic = self.topic(w)
            state = topic.model
            if w in self.checks:
                check = self.verified[w]
                if not check.complete:
                    return dict(
                        text=f"「{w}」尚未完成查證。",
                        winner=None,
                        choices=[],
                        evidence=evidence,
                        physical_authority=False,
                    )
                state = check.state.certificate()
            if w in self.extensions:
                search = self.searches[w]
                if not search.complete:
                    return dict(
                        text=f"「{w}」尚未完成新規則的查證。",
                        winner=None,
                        choices=[],
                        evidence=evidence,
                        physical_authority=False,
                    )
                allowed = search.options(pair)
            else:
                allowed = state.alternatives(pair.votes) if topic.history else []
            if not allowed:
                return dict(
                    text=f"「{w}」還沒有可用的解釋。",
                    winner=None,
                    choices=[],
                    evidence=evidence,
                    physical_authority=False,
                )
            evidence.append(dict(word=w, options=[ANSWERS[i] for i in allowed], **self.status(w)))
            if 0 in outcomes:
                outcomes.remove(0)
                outcomes.update(allowed)
        results = [ANSWERS[k] for k in sorted(outcomes)]
        winner = results[0] if len(results) == 1 else None
        how = "，再比".join(f"「{w}」" for w in words)
        if winner == "一樣":
            text = f"依{how}，兩段相同。"
        elif winner:
            text = f"依{how}，{winner}側更符合。"
        else:
            text = f"依{how}，仍有不同答案。先不選。"
        return dict(
            text=text, winner=winner, choices=results, evidence=evidence, physical_authority=False
        )

    def pack(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            w: [[*entry.pair.pack(), entry.answer] for entry in item.history]
            for w, item in self.items.items()
        }
        if self.checks:
            from .challenges import signature

            result["$checks"] = [
                signature(self.contrast),
                {w: list(a) for w, a in self.checks.items()},
                {w: v.receipt() for w, v in self.verified.items()},
            ]
        if self.extensions:
            from .invention import stamp

            result["$extend"] = [
                stamp(self.policy),
                {w: list(a) for w, a in self.extensions.items()},
                {w: v.receipt() for w, v in self.searches.items()},
            ]
        return result

    @classmethod
    def read(cls, raw: object) -> Comparisons:
        if not isinstance(raw, dict) or not 1 <= len(raw.keys() - {"$checks", "$extend"}) <= MAX_TOPICS:
            raise ValueError("missing comparison book")
        result = {}
        for w, entries in raw.items():
            if w in ("$checks", "$extend"):
                continue
            if not isinstance(entries, list) or not 1 <= len(entries) <= BUDGET:
                raise ValueError("bad comparisons")
            history = []
            for entry in entries:
                if not isinstance(entry, list) or len(entry) != 3:
                    raise ValueError("bad comparison shape")
                left, right, answer = entry
                history.append(Entry(Pair(unpack(left), unpack(right)), answer))
            topic = Topic(tuple(history))
            _ = topic.model
            result[name(w)] = topic
        checks = {}
        contrast = True
        if "$checks" in raw:
            from .challenges import EXTRA, signature

            stamp = raw["$checks"]
            if (
                not isinstance(stamp, list)
                or len(stamp) != 3
                or stamp[0] not in (signature(False), signature(True))
                or not isinstance(stamp[1], dict)
                or not isinstance(stamp[2], dict)
                or set(stamp[1]) != set(stamp[2])
                or not 1 <= len(stamp[1]) <= MAX_TOPICS
            ):
                raise ValueError("incorrect review pool")
            contrast = stamp[0] == signature(True)
            for word, labels in stamp[1].items():
                if word not in result or not isinstance(labels, list) or not 1 <= len(labels) <= EXTRA:
                    raise ValueError("incorrect review trace")
                checks[word] = tuple(labels)
        extended = {}
        policy = 3
        if "$extend" in raw:
            from .invention import LIMIT as STEPS
            from .invention import stamp as grammar

            saved = raw["$extend"]
            if (
                not isinstance(saved, list)
                or len(saved) != 3
                or not isinstance(saved[0], str)
                or saved[0] not in tuple(grammar(i) for i in range(4))
                or not isinstance(saved[1], dict)
                or not isinstance(saved[2], dict)
                or set(saved[1]) != set(saved[2])
                or not 1 <= len(saved[1]) <= MAX_TOPICS
            ):
                raise ValueError("incorrect composition exercises")
            policy = next(i for i in range(4) if saved[0] == grammar(i))
            for word, answers in saved[1].items():
                if word not in result or not isinstance(answers, list) or not 1 <= len(answers) <= STEPS:
                    raise ValueError("incorrect composition trace")
                extended[word] = tuple(answers)
        book = cls(result, checks, contrast, extended, policy)
        if checks:
            _ = book.verified
        if book.pack() != raw:
            raise ValueError("noncanonical comparisons")
        return book
