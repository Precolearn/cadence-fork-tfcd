"""Reversible lab exercises for a partial observer. Simulated answers never enter its learner."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from random import Random
from typing import Any, NamedTuple, Self

from .circuits import CLASSES, DOMAIN, Experiment, Intervention, Reasoner, diagnose, goal_plan, perform
from .experience import PUBLIC, tape
from .intervals import GAP, INVALID
from .joint import Joint, validate_rules
from .joint_rules import MEMBERS, POSSIBLE, Relation, insert
from .joint_stream import reading
from .rhythm import number
from .selective import SITES

SIM = "lights"
KINDS = (SIM, *PUBLIC)
CAPACITY = 8
COLUMNS = 12
SEED = 837295
DEFAULT = 2 * 16 + 6
HISTORY = 8
SIM_DOMAINS = {DOMAIN[6], DOMAIN[9]}


def valid_name(s: object) -> bool:
    return isinstance(s, str) and bool(re.fullmatch("[一-鿿a-zA-Z][一-鿿a-zA-Z0-9]{0,11}", s))


def passive(mechanism: int, t: int) -> int:
    # The enumeration depends only on observable support, not the hidden causal orientation.
    return POSSIBLE[DOMAIN[mechanism]][Random(SEED + t).randrange(4)]


def public_value(kind: str, cursor: int) -> tuple[int, int, bool] | None:
    source = tape(kind)
    j = cursor
    while j < len(source) and source[j] % GAP == INVALID:
        j += 1
    if j >= len(source):
        return None
    code = source[j]
    return j + 1, code % GAP, not cursor or j > cursor or code >= GAP


class Mark(NamedTuple):
    at: int
    mask: int
    truth: int
    guess: int
    direct: int
    forced: int
    promoted: int
    lost: int
    gap: bool

    @classmethod
    def read(cls, row: list[Any], cursor: int, kind: str) -> Self:
        t, m, y, g, d, f, p, r, gap = row
        if (
            not number(t, cursor)
            or not number(m, 7)
            or type(gap) is not bool
            or any(number(v, 7) != v for v in (y, g, d, f, p, r))
            or (y ^ g) & m
            or (y ^ d) & m
            or f & m
            or p & r
            or (f & (g ^ d) != (g ^ d) and m.bit_count() == 2)
            or (p and m != 7)
        ):
            raise ValueError("invalid observed channel")
        if kind != SIM and tape(kind)[t - 1] % GAP != y:
            raise ValueError("different recorded activity")
        return cls(*row)


@lru_cache(maxsize=2)
def observed_only(kind: str) -> bytes:
    # For checking saved ordinals against the immutable public file, never a learner input.
    return tape(kind).translate(None, bytes((INVALID, GAP + INVALID)))


@dataclass(slots=True)
class Page:
    kind: str
    joint: Joint = field(default_factory=Joint)
    cursor: int = 0
    errors: int = 0
    baseline: int = 0
    whole: int = 0
    observations: list[int] = field(default_factory=lambda: [0] * 8)
    recent: tuple[Mark, ...] = ()

    @property
    def rounds(self) -> int:
        return self.joint.schedule.rounds

    @property
    def end(self) -> bool:
        return self.kind != SIM and public_value(self.kind, self.cursor) is None

    def advance(self, simulation: int) -> Mark | None:
        # Fix the request without inspecting this moment. Only the scorer sees truth below.
        plan = self.joint.request()
        if self.kind == SIM:
            t = self.cursor + 1
            y = passive(simulation, t)
            gap = not self.cursor
        else:
            source = public_value(self.kind, self.cursor)
            if source is None:
                return None
            t, y, gap = source
        req = reading(plan.mask, y)
        r = self.joint.receive(req, gap=gap)
        if r.plan != plan:
            raise ValueError("request changed")
        self.cursor = t
        self.errors += (r.proposed ^ y).bit_count()
        self.baseline += (r.direct ^ y).bit_count()
        self.whole += int(r.proposed != y)
        if plan.mask == 7:
            self.observations[r.measured] += 1
        entry = Mark(
            t,
            plan.mask,
            y,
            r.proposed,
            r.direct,
            r.reasoning.constrained,
            r.promoted,
            r.reasoning.conflict,
            gap,
        )
        self.recent = (*self.recent[1 - COLUMNS :], entry)
        return entry

    def pack(self) -> list[Any]:
        return [
            self.joint.pack(),
            self.cursor,
            self.errors,
            self.baseline,
            self.whole,
            self.observations[:],
            [list(r) for r in self.recent],
        ]

    def validate_evidence(self, named: list[Meaning], controls: int) -> None:
        book = self.joint.schedule
        ledger: dict[int, int] = {}

        def witness(t: int, y: int) -> None:
            if ledger.setdefault(t, y) != y:
                raise ValueError("different values for the same joint observation")

        for meaning in named:
            if meaning.table.promoted > self.joint.rules.tables[meaning.site].promoted:
                raise ValueError("name learned before its supporting table")
            for k, row in enumerate(meaning.table.rows):
                if row is None:
                    raise ValueError("unconfirmed label")
                for t in {row.first, row.recent}:
                    witness(t, insert(meaning.site, k, row.outcome))
        for i, table in enumerate(self.joint.rules.tables):
            for k, w in enumerate(table.rows):
                if w:
                    for t in {w.first, w.recent}:
                        witness(t, insert(i, k, w.outcome))
        start = self.rounds - len(self.recent)
        masks: dict[int, int] = {}
        hidden: dict[int, int] = {}
        for t, mark in enumerate(self.recent, start + 1):
            if mark.mask == 7:
                witness(t, mark.truth)
            masks[t] = mark.mask.bit_count()
            group = (t - 1) // 3
            prev = hidden.get(group, 0)
            if prev & (7 ^ mark.mask):
                raise ValueError("site missed twice in one group")
            hidden[group] = prev | (7 ^ mark.mask)
            if self.kind == SIM:
                if mark.truth != passive(DEFAULT, t) and (
                    not controls or mark.truth != passive(DEFAULT ^ 15, t)
                ):
                    raise ValueError("impossible simulated reading")
            else:
                data = tape(self.kind)
                if mark.gap != (t == 1 or data[mark.at - 1] >= GAP or data[mark.at - 2] % GAP == INVALID):
                    raise ValueError("wrong public boundary")
        if self.rounds % 3 and hidden[self.rounds // 3] != book.used:
            raise ValueError("different site budget")
        for window in range(start // 12, (self.rounds + 11) // 12):
            # Only one [1,3,2] triple per window. The rest must have [2,2,2].
            slots = {(t - 1) % 12: v for t, v in masks.items() if (t - 1) // 12 == window}
            if not any(
                all(
                    (1 if j == offset else 3 if j == offset + 1 else 2) == count
                    for j, count in slots.items()
                )
                for offset in (0, 3, 6, 9)
                if window != self.rounds // 12
                or (book.booked < 0 and offset >= self.rounds % 12)
                or offset == 3 * book.booked
            ):
                raise ValueError("impossible observation schedule")
        validate_rules(self.joint.rules, book, ledger)
        available = self.observations[:]
        for instant, value in ledger.items():
            available[value] -= 1
            if instant in masks and masks[instant] != 3:
                raise ValueError("not a joint observation")
            if self.kind == SIM:
                if passive(DEFAULT, instant) != value and (
                    not controls or passive(DEFAULT ^ 15, instant) != value
                ):
                    raise ValueError("impossible simulated example")
            elif observed_only(self.kind)[instant - 1] % GAP != value:
                raise ValueError("different public example")
        if min(available) < 0:
            raise ValueError("too few examples")

    @classmethod
    def read(cls, d: list[Any], kind: str) -> Self:
        raw, t, total, baseline, whole, full, marks = d
        model = Joint.read(raw)
        book = model.schedule
        n = book.rounds
        number(t)
        if (
            model.schedule.method != "adaptive"
            or (kind == SIM and t != n)
            or (kind != SIM and not n <= t <= len(tape(kind)))
        ):
            raise ValueError("incorrect timeline")
        limit = n + int(book.pending)
        number(total, limit)
        number(baseline, limit)
        number(whole, total)
        if (
            whole * 2 < total
            or whole > n
            or len(full) != 8
            or sum(number(v, book.joint) for v in full) != book.joint
            or len(marks) != min(n, COLUMNS)
        ):
            raise ValueError("incomplete activity grade")
        rows = tuple(Mark.read(r, t, kind) for r in marks)
        if rows and rows[-1].at != t:
            raise ValueError("incorrect last observation")
        if kind != SIM:
            recorded = tape(kind)
            if t - recorded.count(INVALID, 0, t) - recorded.count(GAP + INVALID, 0, t) != n:
                raise ValueError("different number of observed positions")
        start = n - len(rows)
        last = start
        available = full[:]
        errors = unassisted = bad = 0
        for index, row in enumerate(rows, start + 1):
            if row.at <= last or (kind == SIM and (row.at != index or row.gap != (index == 1))):
                raise ValueError("nonchronological replay")
            if (
                kind != SIM
                and (index == 1 or index > start + 1)
                and public_value(kind, last) != (row.at, row.truth, row.gap)
            ):
                raise ValueError("different segment")
            last = row.at
            if row.mask == 7:
                available[row.truth] -= 1
            errors += (row.truth ^ row.guess).bit_count()
            unassisted += (row.truth ^ row.direct).bit_count()
            bad += int(row.truth != row.guess)
        if min(available) < 0 or not (
            0 <= total - errors <= start + 1
            and 0 <= baseline - unassisted <= start + 1
            and 0 <= whole - bad <= start
        ):
            raise ValueError("incorrect score")
        if not start and (total != errors or baseline != unassisted or whole != bad):
            raise ValueError("different initial score")
        if rows:
            recent = model.associations.recent
            if rows[-1].mask != sum(1 << i for i in SITES if recent[i].age == 1) or any(
                recent[i].bit != (rows[-1].truth >> i & 1) for i in SITES if recent[i].age == 1
            ):
                raise ValueError("unfaithful latest reading")
        # A name or explanatory row must refer to an actual joint sample.
        for i, table in enumerate(model.rules.tables):
            for k, item in enumerate(table.rows):
                if not item:
                    continue
                y = insert(i, k, item.outcome)
                if full[y] < 1 + int(item.checked):
                    raise ValueError("unobserved supporting value")
                for seen in (item.first, item.recent):
                    if seen > start and (
                        rows[seen - start - 1].mask != 7 or rows[seen - start - 1].truth != y
                    ):
                        raise ValueError("missing supporting observation")
        out = cls(kind, model, t, total, baseline, whole, full[:], rows)
        if n <= COLUMNS:
            copy = cls(kind)
            for early in rows:
                copy.advance(DEFAULT if DOMAIN[DEFAULT] >> early.truth & 1 else DEFAULT ^ 15)
            if copy.pack() != d:
                raise ValueError("initial replay mismatch")
        if out.pack() != d:
            raise ValueError("invalid lesson")
        return out


class Meaning(NamedTuple):
    kind: str
    site: int
    table: Relation

    @property
    def domain(self) -> int:
        if self.table.code is None:
            raise ValueError("unverified word")
        return MEMBERS[self.site][self.table.code]

    def pack(self) -> list[Any]:
        return [self.kind, self.site, self.table.pack()]

    @classmethod
    def read(cls, d: list[Any], pages: dict[str, Page]) -> Self:
        source, site, item = d
        p = pages[source]
        number(site, 2)
        ledger: dict[int, int] = {}
        rule = Relation.read(item, site, p.rounds, ledger)
        if (
            rule.code is None
            or len(ledger) != 8
            or len({(i - 1) // 12 for i in ledger}) != 8
            or any((t - 1) % 3 != 1 for t in ledger)
        ):
            raise ValueError("an unobserved name")
        out = cls(source, site, rule)
        if any(p.observations[y] < 2 for y in POSSIBLE[out.domain]):
            raise ValueError("unobserved example")
        for t, y in ledger.items():
            k = t - p.rounds + len(p.recent) - 1
            if k >= 0 and (p.recent[k].mask != 7 or p.recent[k].truth != y):
                raise ValueError("different supporting observation")
        return out


class Goal(NamedTuple):
    target: int
    value: int

    @classmethod
    def read(cls, target: object, value: object) -> Self:
        return cls(number(target, 2), number(value, 1))


def plan_for(domain: int, options: tuple[int, ...], goal: Goal | None) -> tuple[str, Experiment | None]:
    if goal is None:
        return ("ready" if options else "learning"), diagnose(domain, options)
    return goal_plan(domain, options, goal.target, goal.value)


class Result(NamedTuple):
    at: int
    domain: int
    options: tuple[int, ...]
    goal: Goal | None
    trial: Intervention
    effect: str
    updated: tuple[int, ...]

    @property
    def success(self) -> bool | None:
        if self.goal is None:
            return None
        return (
            self.trial.after is not None and self.trial.after >> self.goal.target & 1 == self.goal.value
        )

    def pack(self) -> list[Any]:
        return [
            self.at,
            self.domain,
            list(self.options),
            list(self.goal) if self.goal is not None else None,
            list(self.trial),
            self.effect,
            list(self.updated),
        ]

    @classmethod
    def read(cls, raw: list[Any], rounds: int) -> Self:
        t, d, opts, g, act, effect, new = raw
        if number(t, rounds) < 86 or not number(d, 255) or d not in CLASSES:
            raise ValueError("different domain")
        actors = tuple(number(i, 47) for i in opts)
        if not actors or actors != tuple(c for c in CLASSES[d] if c in actors):
            raise ValueError("invalid hypothesis set")
        goal = None if g is None else Goal.read(*g)
        command = plan_for(d, actors, goal)[1]
        test = Intervention.read(act)
        if not command or (command.base, command.site) != (test.base, test.site):
            raise ValueError("invalid archived plan")
        if all(perform(m, command) != test for domain in SIM_DOMAINS for m in CLASSES[domain]):
            raise ValueError("impossible simulator response")
        survivors = test.supported(actors)
        fallback = test.supported(CLASSES[d])
        expected = (
            "confirmed"
            if actors == survivors
            else "reduced"
            if survivors
            else "replaced"
            if fallback
            else "suspended"
        )
        if expected != effect or tuple(number(i, 47) for i in new) != (survivors or fallback):
            raise ValueError("unsupported test conclusion")
        return cls(t, d, actors, goal, test, effect, tuple(new))

    @property
    def changed(self) -> bool:
        return self.effect in ("replaced", "suspended")


def attainable(m: int, controls: int) -> bool:
    # A switch either cycles one place or inverts parity. Redundant moves cost two or three.
    site, code = divmod(number(m, 47), 16)
    spare = controls - (site - DEFAULT // 16) % 3 - int(code == 9)
    return code in (6, 9) and spare >= 0 and spare != 1


@dataclass(slots=True)
class Bench:
    # This field belongs to the simulator; only perform() and passive() can use its answer.
    mechanism: int = DEFAULT
    controls: int = 0
    reasoning: Reasoner = field(default_factory=Reasoner)
    trials: int = 0
    presses: int = 0
    revised: int = 0
    latest: Result | None = None
    contrary: tuple[tuple[int, Result], ...] = ()

    def change(self, kind: str) -> None:
        # No callback to the inference side, including when the visible support is unchanged.
        if kind == "reverse":
            self.mechanism ^= 15
        elif kind == "redirect":
            self.mechanism = (self.mechanism + 16) % 48
        else:
            raise ValueError("unknown switch")
        self.controls = number(self.controls + 1)

    def plan(self, goal: Goal | None) -> tuple[str, Experiment | None]:
        return plan_for(self.reasoning.domain, self.reasoning.options(), goal)

    def attempt(self, goal: Goal | None, rounds: int) -> Result:
        command = self.plan(goal)[1]
        if command is None:
            raise ValueError("no plan")
        prior = self.reasoning.options()
        domain = self.reasoning.domain
        test = perform(self.mechanism, command)
        effect = self.reasoning.accept(test, rounds)
        self.trials = number(self.trials + 1)
        self.presses += int(test.after is not None)
        self.latest = Result(rounds, domain, prior, goal, test, effect, self.reasoning.options())
        if self.latest.changed:
            self.revised += 1
            self.contrary = (*self.contrary[1 - HISTORY :], (self.trials, self.latest))
        return self.latest

    def pack(self) -> list[Any]:
        return [
            self.mechanism,
            self.controls,
            self.reasoning.pack(),
            self.trials,
            self.presses,
            self.revised,
            self.latest.pack() if self.latest else None,
            [[j, entry.pack()] for j, entry in self.contrary],
        ]

    @classmethod
    def read(cls, raw: list[Any], p: Page) -> Self:
        m, c, memory, n, b, r, last, history = raw
        number(c)
        number(n)
        number(b, n)
        number(r, n)
        if not attainable(m, c):
            raise ValueError("unknown panel wiring")
        learned = Reasoner.read(memory, p.joint.rules, p.rounds)
        recent = Result.read(last, p.rounds) if last is not None else None
        if len(history) != min(HISTORY, r):
            raise ValueError("missing counterexample")
        records: list[tuple[int, Result]] = []
        previous_id, previous_stamp = max(0, r - HISTORY), 0
        deferred = 0
        for j, raw_result in history:
            trial = Result.read(raw_result, p.rounds)
            if number(j, n) <= previous_id or trial.at < previous_stamp or not trial.changed:
                raise ValueError("invalid revision sequence")
            records.append((j, trial))
            previous_id, previous_stamp = j, trial.at
            deferred += int(trial.trial.after is None)
        if (
            bool(n) != (recent is not None)
            or len(learned.tests) > b
            or not deferred <= n - b <= deferred + max(0, r - HISTORY)
            or (n > b and not learned.after)
            or (learned.after and not r)
            or (not c and r)
            or (n > 0 and p.joint.schedule.joint < 8)
            or (not c and learned.domain and DEFAULT not in learned.options())
            or (
                recent
                and (
                    int(recent.trial.after is not None) > b
                    or int(recent.trial.after is None) > n - b
                    or not set(recent.updated) <= set(CLASSES[recent.domain])
                    or recent.at < previous_stamp
                    or recent.changed != (previous_id == n)
                    or (recent.changed and (not records or records[-1][1] != recent))
                    or (recent.at == p.rounds and recent.updated != learned.options())
                    or (recent.effect == "suspended" and recent.at != learned.after)
                )
            )
        ):
            raise ValueError("incorrect probe budget")
        return cls(m, c, learned, n, b, r, recent, tuple(records))


@dataclass(slots=True)
class Fieldbook:
    pages: dict[str, Page] = field(default_factory=dict)
    bench: Bench = field(default_factory=Bench)
    words: dict[str, Meaning] = field(default_factory=dict)

    def view(self, kind: str) -> Page:
        if kind not in KINDS:
            raise ValueError("unknown source")
        return self.pages.get(kind) or Page(kind)

    def advance(self, kind: str, steps: int, stop: bool) -> int:
        if not number(steps, 256) or type(stop) is not bool:
            raise ValueError("invalid step count")
        page = self.view(kind)
        before = page.rounds
        for _ in range(steps):
            row = page.advance(self.bench.mechanism)
            if row is None:
                break
            if kind == SIM and (row.lost or row.promoted or row.mask == 7):
                self.bench.reasoning.refresh(page.joint.rules)
            if stop and (row.lost or row.promoted):
                break
        if page.rounds != before:
            self.pages[kind] = page
        return page.rounds - before

    def remember(self, kind: str, site: int, word: str) -> None:
        if not valid_name(word) or word in self.words or len(self.words) >= CAPACITY:
            raise ValueError("choose a new name")
        page = self.view(kind)
        rule = page.joint.rules.tables[number(site, 2)]
        self.words[word] = Meaning.read([kind, site, rule.pack()], self.pages)

    def forget(self, kind: str) -> None:
        self.pages.pop(kind, None)
        if kind == SIM:
            self.bench = Bench()
        self.words = {k: v for k, v in self.words.items() if v.kind != kind}

    def pack(self) -> dict[str, Any]:
        return dict(
            pages={k: p.pack() for k, p in self.pages.items()},
            bench=self.bench.pack(),
            words={s: v.pack() for s, v in self.words.items()},
        )

    @classmethod
    def read(cls, raw: dict[str, Any]) -> Self:
        if (
            not set(raw["pages"]) <= set(KINDS)
            or len(raw["words"]) > CAPACITY
            or any(not valid_name(k) for k in raw["words"])
        ):
            raise ValueError("unknown source or name")
        pages = {k: Page.read(v, k) for k, v in raw["pages"].items()}
        b = Bench.read(raw["bench"], pages.get(SIM) or Page(SIM))
        words = {s: Meaning.read(x, pages) for s, x in raw["words"].items()}
        for k, page in pages.items():
            if not page.rounds:
                raise ValueError("empty page")
            page.validate_evidence([w for w in words.values() if w.kind == k], b.controls)
        out = cls(pages, b, words)
        if out.pack() != raw:
            raise ValueError("different fieldbook")
        return out
