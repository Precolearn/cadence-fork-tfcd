"""Separate a symmetric observational relation from directed, single-site experiments.

The twin can prepare a previously seen configuration by restoring its two source
bits. A pulse clamps one bit to its opposite value; only an unforced output
recomputes. No connection to any physical device or to a sensor-reading budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple, Self

from .joint_rules import MEMBERS, POSSIBLE, Relation, Relations, insert, key_of
from .rhythm import number
from .selective import SITES

MECHANISMS = tuple(range(48))
DOMAIN = tuple(MEMBERS[j][k] for j in SITES for k in range(16))
CLASSES = {m: tuple(r for r in MECHANISMS if DOMAIN[r] == m) for m in DOMAIN}
CLASSES[0] = ()


def prepare(mechanism: int, settings: int) -> int:
    """Set only the two inputs. In a changed environment this can miss the requested start."""
    i, u = divmod(number(mechanism, 47), 16)
    k = key_of(i, number(settings, 7))
    return insert(i, k, u >> k & 1)


def pulse(mechanism: int, start: int, site: int) -> int:
    if prepare(mechanism, start) != start:
        raise ValueError("different starting observation")
    toggled = start ^ (1 << number(site, 2))
    return toggled if site == mechanism // 16 else prepare(mechanism, toggled)


def eligible(row: Relation, after: int) -> bool:
    return row.code is not None and all(w and w.first > after for w in row.rows)


def evidence(records: Relations, after: int) -> int:
    # Either complete input table requires four distinct supported configurations.
    # If supported states disagree, no common four-state model is warranted.
    domains = {
        MEMBERS[i][r.code]
        for i, r in enumerate(records.tables)
        if r.code is not None and eligible(r, after)
    }
    return next(iter(domains)) if len(domains) == 1 else 0


class Intervention(NamedTuple):
    base: int
    site: int
    before: int
    after: int | None

    @classmethod
    def read(cls, raw: list[Any]) -> Self:
        prepared, i, a, b = raw
        item = cls(number(prepared, 7), number(i, 2), number(a, 7), None if b is None else number(b, 7))
        if (prepared == a) != (b is not None) or (b is not None and not ((a ^ b) >> i & 1)):
            raise ValueError("incomplete pulse")
        return item

    def supported(self, candidates: tuple[int, ...]) -> tuple[int, ...]:
        if self.after is None:
            return ()
        return tuple(rule for rule in candidates if pulse(rule, self.before, self.site) == self.after)


class Experiment(NamedTuple):
    base: int
    site: int
    outcomes: tuple[int, ...]
    worst: int


def forecast(candidates: tuple[int, ...], base: int, site: int) -> Experiment:
    results = tuple(pulse(rule, base, site) for rule in candidates)
    return Experiment(base, site, results, max(results.count(r) for r in results))


def diagnose(domain: int, candidates: tuple[int, ...]) -> Experiment | None:
    if not candidates:
        return None
    coverage = CLASSES[domain] if len(candidates) == 1 else candidates
    choices = (forecast(coverage, v, i) for v in POSSIBLE[domain] for i in SITES)
    best = min(
        choices, key=lambda a: (a.worst, sum(a.outcomes.count(x) for x in a.outcomes), a.base, a.site)
    )
    return forecast(candidates, best.base, best.site)


def goal_plan(
    domain: int, candidates: tuple[int, ...], target: int, goal: int
) -> tuple[str, Experiment | None]:
    """Use an observed start with the target opposite the goal. Never pulse the target."""
    number(target, 2)
    number(goal, 1)
    if not candidates:
        return "learning", None
    any_success = False
    eligible_start = False
    for base in POSSIBLE[domain]:
        if base >> target & 1 == goal:
            continue
        eligible_start = True
        for i in SITES:
            if i == target:
                continue
            option = forecast(candidates, base, i)
            agree = [v >> target & 1 == goal for v in option.outcomes]
            if all(agree):
                return "ready", option
            any_success |= any(agree)
    return ("no_start" if not eligible_start else "ambiguous" if any_success else "blocked"), None


def perform(mechanism: int, proposal: Experiment) -> Intervention:
    before = prepare(mechanism, proposal.base)
    after = pulse(mechanism, before, proposal.site) if before == proposal.base else None
    return Intervention(proposal.base, proposal.site, before, after)


@dataclass(slots=True)
class Reasoner:
    domain: int = 0
    after: int = 0
    tests: tuple[Intervention, ...] = ()

    def options(self) -> tuple[int, ...]:
        options = CLASSES[self.domain]
        for test in self.tests:
            options = test.supported(options)
        return options

    def refresh(self, tables: Relations) -> None:
        new = evidence(tables, self.after)
        if self.domain != new:
            self.domain = new
            self.tests = ()

    def accept(self, trial: Intervention, position: int) -> str:
        old = self.options()
        if not old or not (self.domain >> trial.base) & 1:
            raise ValueError("unobserved start")
        revised = trial.supported(old)
        if not revised:
            family = CLASSES[self.domain]
            changed = trial.supported(family)
            if not changed:
                self.after = number(position)
                self.tests = ()
                self.domain = 0
                return "suspended"
            self.tests = (trial,)
            return "replaced"
        if revised != old:
            self.tests = (*self.tests, trial)
            return "reduced"
        return "confirmed"

    def pack(self) -> list[Any]:
        return [self.domain, self.after, [list(q) for q in self.tests]]

    @classmethod
    def read(cls, raw: list[Any], tables: Relations, rounds: int) -> Self:
        d, t, items = raw
        number(t, rounds)
        if number(d, 255) != evidence(tables, t) or len(items) > 2:
            raise ValueError("unsupported mechanism")
        result = cls(d, t)
        for item in items:
            if result.accept(Intervention.read(item), rounds) != "reduced":
                raise ValueError("not informative")
        if result.pack() != raw:
            raise ValueError("invalid test history")
        return result
