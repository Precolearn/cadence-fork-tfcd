"""Small deterministic hypotheses inferred exclusively from complete, explicitly requested triples."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NamedTuple, Self

from .rhythm import number
from .selective import ALL_SITES, SITES, Reading

UNKNOWN = 255
FULL = tuple(range(8))


def key_of(i: int, value: int) -> int:
    """Delete bit i without permuting either of the two remaining bits."""
    return (value & ((1 << i) - 1)) | ((value >> (i + 1)) << i)


def insert(i: int, context: int, y: int) -> int:
    low = context & ((1 << i) - 1)
    return low | (y << i) | ((context - low) << 1)


# An 8-bit set of three-bit worlds. A one in bit v means that state v is possible.
VISIBLE = tuple(tuple(sum(1 << v for v in FULL if v & mask == value) for value in FULL) for mask in FULL)
POSSIBLE = tuple(tuple(v for v in FULL if bits >> v & 1) for bits in range(256))
MEMBERS = tuple(
    tuple(sum(1 << insert(i, k, (table >> k) & 1) for k in range(4)) for table in range(16))
    for i in SITES
)


def unpack_reading(row: Reading) -> tuple[int, int]:
    if type(row) is not tuple or len(row) != 3:
        raise ValueError("expected three slots")
    mask = seen = 0
    for i, bit in enumerate(row):
        if bit is not None:
            mask |= 1 << i
            seen |= number(bit, 1) << i
    return mask, seen


def dependencies(target: int, table: int) -> int:
    """Retain an input exactly if flipping it changes the fitted truth table in some context."""
    number(target, 2)
    number(table, 15)
    result = 0
    for i in SITES:
        if i != target:
            flip = key_of(target, 1 << i)
            if any((table >> k ^ table >> (k ^ flip)) & 1 for k in range(4)):
                result |= 1 << i
    return result


class Witness(NamedTuple):
    outcome: int
    first: int
    recent: int

    @property
    def checked(self) -> bool:
        return self.recent != self.first


@dataclass(slots=True)
class Relation:
    rows: list[Witness | None] = field(default_factory=lambda: [None] * 4)
    code: int | None = None
    promoted: int = 0
    lost: int = 0

    def reset(self) -> None:
        if self.code is not None:
            self.lost += 1
        self.rows = [None] * 4
        self.code = None

    def update(self, i: int, value: int, t: int) -> None:
        k = key_of(i, value)
        y = value >> i & 1
        prior = self.rows[k]
        if prior is not None and prior.outcome != y:
            self.reset()
            prior = None
        self.rows[k] = Witness(y, prior.recent if prior else t, t)
        if self.code is None and all(w is not None and w.checked for w in self.rows):
            self.code = sum(w.outcome << j for j, w in enumerate(self.rows) if w is not None)
            self.promoted += 1

    def pack(self) -> list[Any]:
        return [self.promoted, self.lost, [list(w) if w else None for w in self.rows]]

    @classmethod
    def read(cls, raw: list[Any], site: int, at: int, ledger: dict[int, int]) -> Self:
        enabled, lost, items = raw
        if type(items) is not list or len(items) != 4:
            raise ValueError("incomplete conditional table")
        result = cls(promoted=number(enabled, at // 8), lost=number(lost, number(enabled)))
        used = set()
        for k, item in enumerate(items):
            if item is None:
                continue
            y, t, u = item
            w = Witness(number(y, 1), number(t, at), number(u, at))
            if not w.first or w.first > w.recent:
                raise ValueError("invalid witness order")
            v = insert(site, k, w.outcome)
            for p in {t, u}:
                if p in used or ledger.setdefault(p, v) != v:
                    raise ValueError("inconsistent joint observations")
                used.add(p)
            result.rows[k] = w
        if all(w and w.checked for w in result.rows):
            result.code = sum(w.outcome << j for j, w in enumerate(result.rows) if w)
        if result.lost + int(result.code is not None) != result.promoted:
            raise ValueError("invalid activation history")
        return result


class Deduction(NamedTuple):
    observed: int
    compatible: int
    conflict: int

    @property
    def constrained(self) -> int:
        if not self.compatible:
            return 0
        return sum(
            1 << i
            for i in SITES
            if self.observed & VISIBLE[1 << i][0]
            and self.observed & VISIBLE[1 << i][1 << i]
            and not (self.compatible & VISIBLE[1 << i][0] and self.compatible & VISIBLE[1 << i][1 << i])
        )


@dataclass(slots=True)
class Relations:
    tables: tuple[Relation, Relation, Relation] = field(
        default_factory=lambda: (Relation(), Relation(), Relation())
    )

    def active(self) -> int:
        return sum(1 << k for k, row in enumerate(self.tables) if row.code is not None)

    def project(self, row: Reading) -> Deduction:
        return self.inspect(*unpack_reading(row))

    def inspect(self, mask: int, bits: int) -> Deduction:
        observed = VISIBLE[mask][bits]
        common = observed
        conflict = 0
        eligible = 0
        for i, relation in enumerate(self.tables):
            if relation.code is None:
                continue
            possible = MEMBERS[i][relation.code]
            if not possible & observed:
                conflict |= 1 << i
            else:
                common &= possible
                eligible |= 1 << i
        if not common:
            # Cannot attribute the conflict to one participating model.
            return Deduction(observed, observed, eligible | conflict)
        return Deduction(observed, common, conflict)

    def apply(self, mask: int, bits: int, t: int) -> tuple[Deduction, int]:
        answer = self.inspect(mask, bits)
        if answer.conflict:
            for i, row in enumerate(self.tables):
                if (answer.conflict >> i) & 1:
                    row.reset()
        promoted = 0
        if mask == ALL_SITES:
            for i, row in enumerate(self.tables):
                old = row.code
                row.update(i, bits, t)
                if old is None and row.code is not None:
                    promoted |= 1 << i
        return answer, promoted

    def pack(self) -> list[Any]:
        return [r.pack() for r in self.tables]

    @classmethod
    def read(cls, raw: list[Any], at: int, ledger: dict[int, int]) -> Self:
        rows = [Relation.read(item, i, at, ledger) for i, item in zip(SITES, raw, strict=True)]
        out = cls((rows[0], rows[1], rows[2]))
        if out.inspect(0, 0).conflict:
            raise ValueError("no state consistent with the active rules")
        return out
