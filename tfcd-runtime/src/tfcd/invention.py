"""Build short integer programs after ordinary words fail to explain the lessons.

No bytecode, model, or expression from a client is executed. At inference only
the still-possible programs run. Separate question selection from transfer.
"""

from __future__ import annotations

import hashlib
import itertools
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .challenges import Challenge, exercises
from .comparisons import N_RULES, Card, Pair, Topic, card, description, features

PROCESS = (
    "取絕對值",
    "取正負號",
    "計算相鄰差",
    "計算隔一格的差",
    "累加",
    "減掉起點",
    "減掉下中位數",
    "倒放",
)
MEASURE = ("末值", "最低值", "最高值", "最大最小差", "總和", "下中位數", "正值個數", "相異值個數")
STEPS = tuple(s for n in range(3) for s in itertools.product(range(len(PROCESS)), repeat=n))
SIZE = N_RULES + 2 * len(STEPS) * len(MEASURE)
ANY = (1 << SIZE) - 1
LIMIT = 18
Votes = tuple[int, int, int]
Counts = tuple[int, int, int, int]


def program(i: int) -> tuple[tuple[int, ...], int]:
    if not N_RULES <= i < SIZE:
        raise ValueError("unknown composition")
    index, end = divmod((i - N_RULES) // 2, len(MEASURE))
    return STEPS[index], end


def formula(i: int) -> str:
    if i < N_RULES:
        return description(i)
    steps, end = program(i)
    return " → ".join([*(PROCESS[j] for j in steps), MEASURE[end] + ("較小" if i % 2 else "較大")])


def process(x: Card, j: int) -> Card:
    # |input| <= 10^9. Python integers also cover the worst case of three sums.
    if j == 0:
        return tuple(map(abs, x))
    if j == 1:
        return tuple((a > 0) - (a < 0) for a in x)
    if j in (2, 3):
        d = j - 1
        return tuple(b - a for a, b in zip(x[:-d], x[d:], strict=True))
    if j == 4:
        return tuple(itertools.accumulate(x))
    if j in (5, 6):
        delta = x[0] if j == 5 else sorted(x)[(len(x) - 1) // 2]
        return tuple(a - delta for a in x)
    if j == 7:
        return x[::-1]
    raise ValueError("unknown signal operation")


def scalar(x: Card, i: int) -> int:
    """Sparse transfer cost depends on the surviving expressions."""
    if i < N_RULES:
        return features(x)[i // 2]
    steps, end = program(i)
    for j in steps:
        x = process(x, j)
    if end == 0:
        return x[-1]
    if end == 1:
        return min(x)
    if end == 2:
        return max(x)
    if end == 3:
        return max(x) - min(x)
    if end == 4:
        return sum(x)
    if end == 5:
        return sorted(x)[(len(x) - 1) // 2]
    if end == 6:
        return sum(a > 0 for a in x)
    return len(set(x))


def values(x: Card) -> list[int]:
    """Compute shared subexpressions once when a teacher supplies an answer."""
    result = list(features(x))
    first = [process(x, k) for k in range(len(PROCESS))]
    variants = itertools.chain([x], first, (process(a, k) for a in first for k in range(len(PROCESS))))
    for v in variants:
        ordered = sorted(v)
        result.extend(
            (
                v[-1],
                ordered[0],
                ordered[-1],
                ordered[-1] - ordered[0],
                sum(v),
                ordered[(len(v) - 1) // 2],
                sum(a > 0 for a in v),
                len(set(v)),
            )
        )
    return result


def bits(v: NDArray[np.bool_]) -> int:
    return int.from_bytes(np.packbits(v, bitorder="little").tobytes(), "little")


@lru_cache(maxsize=2048)
def counts(pair: Pair) -> Votes:
    # Even two cumulative sums and a reduction are <= 64^3 * 10^9.
    left, right = np.array([values(pair.left), values(pair.right)], dtype=np.int64)
    a, b = (bits(np.column_stack((x > y, x < y)).reshape(-1)) for x, y in ((left, right), (right, left)))
    return ANY ^ (a | b), a, b


def indices(mask: int) -> Iterator[int]:
    if not 0 <= mask <= ANY:
        raise ValueError("bad program mask")
    while mask:
        lowest = mask & -mask
        yield lowest.bit_length() - 1
        mask ^= lowest


def sparse(pair: Pair, mask: int) -> list[int]:
    results = set()
    for i in indices(mask):
        a, b = scalar(pair.left, i), scalar(pair.right, i)
        if i % 2:
            a, b = b, a
        results.add(1 if a > b else 2 if a < b else 0)
        if len(results) == 3:
            break
    return sorted(results)


@lru_cache(maxsize=1)
def questions() -> tuple[Pair, ...]:
    """New arithmetic pairs, never reused from the original eight questions."""
    rng = np.random.default_rng(61029991)
    result: list[Pair] = []
    seen = {p.identity for p in exercises()}
    x = np.arange(25)
    for _ in range(4096):
        if len(result) == 384:
            return tuple(result)
        k = len(result)
        u, v = rng.integers(-8, 9, (2, 25))
        d = int(rng.integers(1, 8))
        if k % 3 == 0:
            u = u[x // d]
        elif k % 3 == 1:
            u = np.cumsum(np.sign(u))
        if k % 4 == 0:
            u += rng.integers(-4, 5) * x
        zero = u - u[0]
        options = (
            v,
            u[::-1],
            -u,
            u + d,
            u * 2,
            np.roll(u, d),
            np.sort(u),
            u + v % 3 - 1,
            zero[::-1],
            np.abs(u),
            np.where(x == d, u + 1, u),
            np.where(x < d, u + d, u),
            u[::-1] + u[0] - u[-1],
            np.where(x == 24, u[0], v),
            np.minimum(u, d),
            v // d,
        )
        w = options[k % len(options)]
        a, b = card(u.tolist()), card(w.tolist())
        pair = Pair(a, b) if rng.integers(2) else Pair(b, a)
        if a != b and pair.identity not in seen:
            result.append(pair)
            seen.add(pair.identity)
    raise RuntimeError("could not construct distinct exercises")


@lru_cache(maxsize=1)
def table() -> tuple[Votes, ...]:
    return tuple(counts(p) for p in questions())


@lru_cache(maxsize=1)
def pivots() -> tuple[Pair, ...]:
    rng = np.random.default_rng(809513)
    output: list[Pair] = []
    for i in range(4):
        order = rng.permutation(32)
        x = (order - 16) * (i + 2) + 9 - i
        y = x + (order == 16) * (1 if i < 2 else -1)
        a, b = card(x.tolist()), card(y.tolist())
        output.append(Pair(a, b) if i % 2 else Pair(b, a))
    return tuple(output)


@lru_cache(maxsize=1)
def median_rules() -> int:
    return sum(1 << i for i in range(N_RULES, SIZE) if 6 in program(i)[0] or program(i)[1] == 5)


@lru_cache(maxsize=5)
def stamp(policy: int = 0) -> str:
    if policy:
        if type(policy) is not int or not 1 <= policy <= 3:
            raise ValueError("unrecognized inquiry policy")
        signature = hashlib.sha256(f"tfcd.revisit.v1.{policy}.{stamp()}".encode("ascii"))
        for p in pivots():
            signature.update(struct.pack("<64i", *p.left, *p.right))
        return signature.hexdigest()
    h = hashlib.sha256(b"tfcd.integer.programs.v1")
    for i in range(SIZE):
        h.update((formula(i) + "\n").encode())
    for p, row in zip(questions(), table(), strict=True):
        h.update(struct.pack("<50i", *p.left, *p.right))
        for choice in row:
            h.update(choice.to_bytes((SIZE + 7) // 8, "little"))
    return h.hexdigest()


def update(m: Counts, vote: int) -> Counts:
    a, b, c, d = m
    return a & vote, a | (b & vote), b | (c & vote), c | (d & vote)


def rank(m: Counts, row: Votes) -> tuple[int, ...]:
    values: list[int] = []
    for i in (3, 2, 1, 0):
        lower = m[i - 1] if i else 0
        a, b, c = ((lower | (m[i] & v)).bit_count() for v in row)
        values.extend((max(a, b, c), a * a + b * b + c * c))
    return tuple(values)


@lru_cache(maxsize=1024)
def choose(m: Counts, used: tuple[int, ...]) -> int:
    # Equivalent partitions have the same objective, even after permuting answers.
    # Keep the earliest unused representative and evaluate that cost only once.
    taken = set(used)
    first = next(i for i in range(len(questions())) if i not in taken)
    if m[-1].bit_count() == 1:
        return first
    variants: dict[tuple[int, ...], int] = {}
    for i, (a, b, c) in enumerate(table()):
        if i not in taken:
            cut = tuple(sorted((m[-1] & a, m[-1] & b, m[-1] & c)))
            if cut[-1] != m[-1]:
                variants.setdefault(cut, i)
    return min(variants.values(), key=lambda k: rank(m, table()[k]), default=first)


@dataclass(frozen=True)
class Search:
    masks: Counts
    chosen: tuple[int, ...] = ()
    answers: tuple[int, ...] = ()
    excluded: tuple[int, ...] = ()
    policy: int = 0
    prior: tuple[tuple[Pair, int], ...] = ()

    @classmethod
    def begin(cls, topic: Topic, review: Challenge | None = None, policy: int = 0) -> Search:
        if not topic.history or (review and not review.complete):
            raise ValueError("finish the previous questions before extending")
        stream = [(entry.pair, entry.answer) for entry in topic.history]
        if review:
            stream.extend(
                (exercises(review.contrast)[i], label)
                for i, label in zip(review.chosen, review.answers, strict=True)
            )
        m: Counts = (ANY, ANY, ANY, ANY)
        seen = set()
        for p, label in stream:
            m = update(m, counts(p)[label])
            seen.add(p.identity)
        return cls(
            m,
            excluded=tuple(k for k, p in enumerate(questions()) if p.identity in seen),
            policy=policy,
            prior=tuple(stream) if policy else (),
        )

    @classmethod
    def replay(
        cls, topic: Topic, review: Challenge | None, answers: tuple[int, ...], policy: int = 0
    ) -> Search:
        case = cls.begin(topic, review, policy)
        for answer in answers:
            case = case.accept(answer)
        return case

    @property
    def n(self) -> int:
        return self.masks[-1].bit_count()

    @property
    def complete(self) -> bool:
        return self.n == 0 or len(self.answers) == LIMIT

    def originals(self) -> tuple[tuple[Pair, int], ...]:
        return self.prior + tuple(
            (questions()[k], a) for k, a in zip(self.chosen[:10], self.answers[:10], strict=True)
        )

    def conflict(self) -> int | None:
        # Each past answer stays on the ledger. A later, compatible response
        # closes a challenge without rewriting what was said before.
        previous = self.originals()
        offset = len(questions()) + len(pivots())
        latest = [a for _, a in previous]
        asked = [0] * len(previous)
        for k, y in zip(self.chosen[10:], self.answers[10:], strict=True):
            if k >= offset:
                idx, swap = divmod(k - offset, 2)
                latest[idx] = 3 - y if swap and y else y
                asked[idx] += 1
        options = []
        for i, (pair, _) in enumerate(previous):
            wrong = self.n - (counts(pair)[latest[i]] & self.masks[-1]).bit_count()
            if wrong:
                options.append((-wrong, asked[i], i))
        if not options:
            return None
        _, n, i = min(options)
        return offset + 2 * i + (n + 1) % 2

    def pair(self, k: int) -> Pair:
        if k < len(questions()):
            return questions()[k]
        rest = k - len(questions())
        if rest < len(pivots()):
            return pivots()[rest]
        i, swap = divmod(rest - len(pivots()), 2)
        p = self.originals()[i][0]
        return Pair(p.right, p.left) if swap else p

    def votes(self, k: int) -> Votes:
        return table()[k] if k < len(questions()) else counts(self.pair(k))

    @cached_property
    def question(self) -> int | None:
        if self.complete:
            return None
        n = len(self.answers)
        if self.policy & 1 and 10 <= n < 14 and not self.masks[0]:
            recheck = self.conflict()
            if recheck is not None:
                return recheck
        if self.policy & 2 and n >= 14 and self.masks[-1] & median_rules():
            return len(questions()) + n - 14
        return choose(self.masks, self.excluded + self.chosen)

    def accept(self, label: int) -> Search:
        i = self.question
        if i is None or type(label) is not int or not 0 <= label <= 2:
            raise ValueError("no open composition question")
        return Search(
            update(self.masks, self.votes(i)[label]),
            (*self.chosen, i),
            (*self.answers, label),
            self.excluded,
            self.policy,
            self.prior,
        )

    def receipt(self) -> str:
        h = hashlib.sha256(b"tfcd.composition.receipt.v1")
        for index, answer in zip(self.chosen, self.answers, strict=True):
            h.update(struct.pack("<HB", index, answer))
            if self.policy:
                p = self.pair(index)
                h.update(struct.pack(f"<{2 * len(p.left)}i", *p.left, *p.right))
        for m in self.masks:
            h.update(m.to_bytes((SIZE + 7) // 8, "little"))
        return h.hexdigest()

    def options(self, pair: Pair) -> list[int]:
        return sparse(pair, self.masks[-1]) if self.complete else []

    def status(self) -> dict[str, Any]:
        reading = [formula(i) for i in itertools.islice(indices(self.masks[-1]), 4)]
        if not self.n:
            text = "目前的步驟組合也無法解釋示範，暫停使用。"
        elif not self.complete:
            text = "正在組合新規則，收集完 18 筆回答前暫停使用。"
        elif self.n == 1:
            text = "一種寫法符合示範。" + reading[0] + "。"
        else:
            text = f"有 {self.n} 種寫法符合示範。同意時才選。"
        return dict(
            extended=len(self.answers),
            disagreements=next((n for n, m in enumerate(self.masks) if m), None),
            capacity=SIZE,
            complete=self.complete,
            survivors=self.n,
            perfect=self.masks[0].bit_count(),
            disputed=[],
            readings=reading,
            can_ask=not self.complete,
            text=text,
        )
