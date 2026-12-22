"""Choose which two activity channels to request before receiving a second of data.

No outcome for the unrequested channel is accepted. Only pairs which were seen
together can update the association table. No estimate becomes a measurement.
"""

from __future__ import annotations

from base64 import b64decode, b64encode
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Self

from .rhythm import number

UNIT = 4096
CONTEXTS = 19
STRIDE = 3 + CONTEXTS * (1 + 2 * 4)
WIDTH = 3 * STRIDE * 2
SITES = (0, 1, 2)
ALL_SITES = 7


class Recent(NamedTuple):
    bit: int = 0
    age: int = 0
    run: int = 0

    def context(self) -> int:
        if not self.age:
            return 0
        return 1 + 9 * self.bit + 3 * (self.age - 1) + self.run - 1

    def observe(self, value: int | None) -> Recent:
        if value is None:
            return Recent(self.bit, self.age + 1, self.run) if self.age else self
        return Recent(value, 1, min(3, self.run + 1) if value == self.bit else 1)

    @classmethod
    def read(cls, raw: list[int]) -> Recent:
        y, g, n = raw
        result = cls(number(y, 1), number(g, 3), number(n, 3))
        if bool(n) != bool(g) or (y and not g):
            raise ValueError("invalid observation age")
        return result


BLANK = (Recent(), Recent(), Recent())
History = tuple[Recent, Recent, Recent]
Reading = tuple[int | None, int | None, int | None]


class Request(NamedTuple):
    missing: int
    allowed: int
    risk: tuple[int, int, int]

    @property
    def visible(self) -> int:
        return ALL_SITES ^ (1 << self.missing)


class Estimate(NamedTuple):
    request: Request
    measured: int
    likelihood: int
    prior: int
    previous: int
    changed: int | None

    @property
    def hidden(self) -> int:
        return int(self.likelihood > UNIT // 2 or (self.likelihood == UNIT // 2 and self.previous == 1))

    @property
    def guess(self) -> int:
        return self.measured | self.hidden << self.request.missing

    @property
    def options(self) -> tuple[int, int]:
        return (self.measured, self.measured | (1 << self.request.missing))


def local(i: int, c: Recent) -> int:
    return i * STRIDE + 3 + c.context()


def association(i: int, j: int, past: History, bits: int) -> int:
    """The target context, identity of the second site, its value and whether it changed."""
    other = past[j]
    observed = bits >> j & 1
    mode = observed + 2 * int(bool(other.age) and observed != other.bit)
    rank = j - int(j > i)
    return i * STRIDE + 3 + CONTEXTS + 8 * past[i].context() + 4 * rank + mode


@dataclass(slots=True)
class Attention:
    rounds: int = 0
    used: int = 0
    recent: History = BLANK
    counts: bytearray = field(default_factory=lambda: bytearray(WIDTH))

    def smooth(self, index: int, prior: int, strength: int) -> int:
        n0, n1 = self.counts[2 * index], self.counts[2 * index + 1]
        n = n0 + n1 + strength
        score = (n1 * UNIT + prior * strength + n // 2) // n
        return min(UNIT - 1, max(1, score))

    def prior(self, i: int, c: Recent) -> int:
        if c.age:
            backoff = self.smooth(i * STRIDE + 1 + c.bit, (1 + 6 * c.bit) * UNIT // 8, 8)
        else:
            backoff = self.smooth(i * STRIDE, UNIT // 2, 2)
        return self.smooth(local(i, c), backoff, 8)

    def request(self, *, cycle: tuple[int, int, int] | None = None) -> Request:
        """Each site is omitted once per three complete seconds, including across gaps."""

        def uncertainty(i: int) -> int:
            p = self.prior(i, self.recent[i])
            return min(p, UNIT - p)

        risk = (uncertainty(0), uncertainty(1), uncertainty(2))
        allowed = ALL_SITES ^ self.used
        if cycle is not None:
            if sorted(cycle) != [0, 1, 2] or any(type(i) is not int for i in cycle):
                raise ValueError("invalid rotation")
            hidden = cycle[self.rounds % 3]
            if not (allowed >> hidden & 1):
                raise ValueError("incompatible rotation")
        else:
            hidden = min(
                (i for i in SITES if allowed >> i & 1), key=lambda i: (risk[i], (i - self.rounds) % 3)
            )
        return Request(hidden, allowed, risk)

    def add(self, index: int, y: int) -> None:
        offset = 2 * index
        total = self.counts[offset] + self.counts[offset + 1]
        if total >= 254:
            self.counts[offset] //= 2
            self.counts[offset + 1] //= 2
        self.counts[offset + y] += 1

    def receive(
        self, reading: Reading, *, gap: bool, cycle: tuple[int, int, int] | None = None
    ) -> Estimate:
        req = self.request(cycle=cycle)
        i = req.missing
        if (
            type(reading) is not tuple
            or len(reading) != 3
            or reading[i] is not None
            or type(gap) is not bool
        ):
            raise ValueError("unrequested data")
        bits = sum(number(reading[j], 1) << j for j in SITES if j != i)
        rounds = number(self.rounds + 1)
        past = BLANK if gap else self.recent
        before = self.prior(i, past[i])
        up = UNIT - before
        down = before
        visible = [j for j in SITES if j != i]
        # Combine the two fitted odds, dividing out the common prior once.
        # Dependence between sensors can make the resulting estimate overconfident.
        for j in visible:
            p = self.smooth(association(i, j, past, bits), before, 12)
            up *= p
            down *= UNIT - p
        prob = min(UNIT - 1, max(1, (up * UNIT + (up + down) // 2) // (up + down)))
        changed = None
        for j in visible:
            v = bits >> j & 1
            if past[j].age == 1:
                changed = (changed or 0) | (int(v != past[j].bit) << j)
        estimate = Estimate(req, bits, prob, before, past[i].bit, changed)
        for j, k in (visible, visible[::-1]):
            v = bits >> j & 1
            self.add(j * STRIDE, v)
            if past[j].age:
                self.add(j * STRIDE + 1 + past[j].bit, v)
            self.add(local(j, past[j]), v)
            self.add(association(j, k, past, bits), v)

        def update(j: int) -> Recent:
            return past[j].observe(None if i == j else bits >> j & 1)

        self.recent = (update(0), update(1), update(2))
        self.rounds = rounds
        self.used = (self.used | (1 << i)) if rounds % 3 else 0
        return estimate

    def pack(self) -> dict[str, Any]:
        return dict(
            rounds=self.rounds,
            used=self.used,
            recent=[list(r) for r in self.recent],
            pairs=b64encode(self.counts).decode("ascii"),
        )

    @classmethod
    def read(cls, raw: dict[str, Any]) -> Self:
        rounds = number(raw["rounds"])
        used = number(raw["used"], 7)
        a, b, c = raw["recent"]
        words = raw["pairs"]
        if not isinstance(words, str) or len(words) != 4 * ((WIDTH + 2) // 3):
            raise ValueError("bad association size")
        log = bytearray(b64decode(words, validate=True))
        if len(log) != WIDTH:
            raise ValueError("bad counter size")
        result = cls(rounds, used, (Recent.read(a), Recent.read(b), Recent.read(c)), log)
        block, tail = divmod(rounds, 3)
        if (
            used.bit_count() != tail
            or result.pack() != raw
            or sum(s.age == 1 for s in result.recent) != (2 if rounds else 0)
        ):
            raise ValueError("invalid request history")

        def check(sum_rows: int, n: int) -> None:
            if sum_rows > n or (sum_rows != n and (n <= 254 or sum_rows < 127)):
                raise ValueError("unreachable counts")

        counts = [log[k] + log[k + 1] for k in range(0, WIDTH, 2)]
        if any(n > 254 for n in counts):
            raise ValueError("association overflow")
        for i, cue in enumerate(result.recent):
            observed = rounds - block - (used >> i & 1)
            if (
                cue.age + cue.run > rounds + 1
                or cue.run > observed
                or (tail and cue.age != 1 and not (used >> i & 1))
                or (tail != 1 and cue.age == 3)
            ):
                raise ValueError("disconnected observation history")
            base = i * STRIDE
            check(counts[base], observed)
            check(sum(counts[base + 3 : base + 3 + CONTEXTS]), observed)
            if sum(counts[base + 1 : base + 3]) > observed:
                raise ValueError("invalid marginal totals")
            for j in SITES:
                if i == j:
                    continue
                # A pair can only be observed when the remaining channel is absent.
                k = 3 - i - j
                start = base + 3 + CONTEXTS + 4 * (j - int(j > i))
                check(
                    sum(sum(counts[h : h + 4]) for h in range(start, start + 8 * CONTEXTS, 8)),
                    block + (used >> k & 1),
                )
        return result
