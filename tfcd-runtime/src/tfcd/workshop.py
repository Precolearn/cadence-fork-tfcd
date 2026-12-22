"""A persistent agent for the three workrooms. Only the host sees the simulator.

Local experiments authorize schedules, borrowed structure only chooses tests.
At most one station can change the inventory in an advance. Completed chains
become skills; a disconfirmed dependency invalidates just its descendants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .induction import State, point
from .materials import Skill, compose, inspection, next_goal
from .recipes import ALL, COUNT, SLOTS, Flash, Notebook, integer
from .relations import Parallels, propose
from .workrooms import ROOMS
from .worlds import SIZE

LOG_SIZE = 48
TRIALS = ("name", "split", "local", "review", "revisit")
ACTIONS = ("make", "blocked", "changed", "navigation")
Tag = tuple[int, ...]


@dataclass(slots=True)
class Page:
    book: Notebook = field(default_factory=Notebook)
    skills: dict[int, Skill] = field(default_factory=dict)
    trips: list[int] = field(default_factory=lambda: [0] * COUNT)
    inspections: int = 0
    questions: int = 0
    transfers: int = 0
    withdrawals: int = 0
    recalled: int = 0

    @property
    def names(self) -> tuple[str, ...]:
        labels = [f"燈 {i + 1}" for i in SLOTS]
        for button in self.book.switches.values():
            labels[button.lamp] = button.identity.name
        return tuple(labels)

    @property
    def completed(self) -> int:
        return sum(self.trips)

    def pack(self) -> list[Any]:
        return [
            self.book.pack(),
            [self.skills[k].pack() for k in sorted(self.skills)],
            list(self.trips),
            self.inspections,
            self.questions,
            self.transfers,
            self.withdrawals,
            self.recalled,
        ]

    @classmethod
    def read(cls, row: list[Any], clock: int) -> Page:
        raw, skills, tasks, *counts = row
        if len(tasks) != COUNT or len(skills) > COUNT or len(counts) != 5:
            raise ValueError("invalid workroom size")
        book = Notebook.read(raw, clock)
        page = cls(book, {}, [integer(t, clock) for t in tasks], *(integer(t, clock) for t in counts))
        if (
            page.completed > clock
            or page.questions > clock
            or page.transfers > page.questions
            or len(book.switches) > page.questions
            or page.inspections > page.completed
            or page.recalled > page.completed
            or (page.completed and not book.calibrated)
        ):
            raise ValueError("workroom totals")
        for item in skills:
            entry = Skill.read(item, clock, book)
            if not page.trips[entry.target] or entry.target in page.skills:
                raise ValueError("unobserved skill")
            page.skills[entry.target] = entry
        if row != page.pack():
            raise ValueError("noncanonical workroom")
        return page


@dataclass(frozen=True, slots=True)
class Intent:
    kind: str
    key: int
    mask: int
    options: int
    route: Tag = ()
    offset: int = 0
    recall: bool = False

    @property
    def target(self) -> int | None:
        return self.route[-1] if self.route else None


@dataclass(frozen=True, slots=True)
class Entry:
    when: int
    place: str
    kind: str
    key: int
    mask: int
    lamp: int
    success: bool
    before: int
    after: int
    options: int
    conflict: bool
    removed: int
    route: Tag
    recall: bool
    keys: Tag
    path: tuple[State, ...]
    receipt: str

    @property
    def delivered(self) -> bool:
        return self.kind == "make" and bool(self.route) and self.lamp == self.route[-1]

    def pack(self) -> list[Any]:
        return [
            self.when,
            self.place,
            self.kind,
            self.key,
            self.mask,
            self.lamp,
            self.success,
            self.before,
            self.after,
            self.options,
            self.conflict,
            self.removed,
            list(self.route),
            self.recall,
            list(self.keys),
            [list(s) for s in self.path],
            self.receipt,
        ]

    @classmethod
    def read(cls, data: list[Any], clock: int, pages: dict[str, Page]) -> Entry:
        (
            t,
            name,
            kind,
            key,
            mask,
            lamp,
            ok,
            old,
            new,
            options,
            lost,
            removed,
            steps,
            use,
            keys,
            path,
            receipt,
        ) = data
        if (
            not integer(t, clock)
            or name not in pages
            or kind not in (*TRIALS, *ACTIONS)
            or not all(type(flag) is bool for flag in (ok, lost, use))
            or len(steps) > COUNT
            or len(keys) > 8
            or len(path) > 9
            or not isinstance(receipt, str)
            or len(receipt) != 64
            or set(receipt) - set("0123456789abcdef")
        ):
            raise ValueError("invalid observation")
        integer(key, COUNT - 1)
        integer(mask, ALL)
        integer(lamp, COUNT - 1)
        integer(old, 50)
        integer(new, 50)
        integer(options, 120)
        integer(removed, COUNT)
        route = tuple(integer(v, COUNT - 1) for v in steps)
        page = pages[name]
        if (
            not new
            or key not in page.book.switches
            or page.book.switches[key].lamp != lamp
            or t < page.book.at(lamp).discovered
            or bool(route) != (kind in ACTIONS)
            or (not lost and removed)
            or (kind == "name") != (old == 0)
            or (kind == "name" and (not ok or mask != ALL))
            or (kind != "name" and bool(mask >> lamp & 1))
            or len(set(route)) != len(route)
        ):
            raise ValueError("invalid lamp or premise")
        trail = tuple(point(s, SIZE) for s in path)
        if route:
            if (
                lamp not in route
                or mask != sum(1 << v for v in route[: route.index(lamp)])
                or (kind == "make" and (not ok or lost))
                or (kind in ("blocked", "changed") and (ok or not lost))
                or (kind in ("make", "changed") and len(trail) != len(keys) + 1)
            ):
                raise ValueError("invalid assembly")
        elif keys or trail or use:
            raise ValueError("unearned movement")
        return cls(
            t,
            name,
            kind,
            key,
            mask,
            lamp,
            ok,
            old,
            new,
            options,
            lost,
            removed,
            route,
            use,
            tuple(integer(k, 3) for k in keys),
            trail,
            receipt,
        )


@dataclass(slots=True)
class Workshop:
    seed: int
    pages: dict[str, Page] = field(default_factory=lambda: {name: Page() for name in ROOMS})
    # Environment revisions are host state. No policy reads them.
    shifts: dict[str, int] = field(default_factory=lambda: {"track": 0, "tanks": 0, "gear": 1})
    place: str = "track"
    plan: Tag = ()
    offset: int = 0
    reused: bool = False
    request: int | None = None
    events: list[Entry] = field(default_factory=list)
    turns: int = 0
    distance: int = 0
    checks: int = 0
    attempts: int = 0
    focus: bool = False

    @property
    def page(self) -> Page:
        return self.pages[self.place]

    @property
    def stock(self) -> int:
        return sum(1 << i for i in self.plan[: self.offset])

    @property
    def total(self) -> int:
        return sum(v.completed for v in self.pages.values())

    def transfer(self) -> Parallels:
        source = self.pages["track"].book if self.place != "track" else None
        return Parallels.find(source, self.page.book)

    def choose(self) -> Intent:
        page = self.page
        book = page.book
        chart = book.chart
        if chart is None:
            prior = self.transfer()
            q = propose(book, prior)
            if not q:
                raise ValueError("uncertain but no separating question")
            mode = "name" if q.key not in book.switches else ("split" if q.borrowed else "local")
            return Intent(mode, q.key, q.mask, len(prior.matches))
        if not self.plan and page.inspections < page.completed:
            lamp, mask, rival = inspection(book, page.inspections, self.focus)
            return Intent("revisit" if rival else "review", book.at(lamp).key, mask, 0)
        chain = self.plan
        use = self.reused
        if not chain:
            goal = self.request
            if goal is None:
                least = min(page.trips)
                # Once all least-tried targets have skills, ranking can use cached lengths.
                candidates = [i for i in SLOTS if page.trips[i] == least]
                if all(i in page.skills and page.skills[i].valid(book) for i in candidates):
                    goal = max(candidates, key=lambda i: (len(page.skills[i].steps), -i))
                else:
                    goal, survey = next_goal(book, tuple(page.trips))
                    chain = survey.steps
            skill = page.skills.get(goal)
            if skill and skill.valid(book):
                chain = skill.steps
                use = True
            elif not chain:
                result = compose(Parallels().support(book, provisional=False), goal)
                if result is None:
                    raise ValueError("no current sequence to that lamp")
                chain = result.steps
        return Intent("make", book.at(chain[self.offset]).key, self.stock, 0, chain, self.offset, use)

    def issue(self, target: int) -> None:
        if self.plan or self.request is not None or self.page.book.chart is None:
            raise ValueError("finish learning or the current order first")
        self.request = integer(target, COUNT - 1)

    def visit(self, name: str) -> None:
        if name not in self.pages or self.plan or self.request is not None:
            raise ValueError("cannot leave an open order")
        self.place = name

    def notice(
        self,
        intent: Intent,
        signal: Flash | None,
        tick: int,
        receipt: str,
        *,
        outcome: str | None = None,
        keys: Tag = (),
        path: tuple[State, ...] = (),
        batch: int = 3,
    ) -> Entry:
        """Accept a host observation only for the current request."""
        if (
            not integer(batch, 3)
            or intent != self.choose()
            or (self.events and tick <= self.events[-1].when)
        ):
            raise ValueError("outdated workshop request")
        label = outcome or intent.kind
        if intent.kind == "make":
            if label not in ACTIONS or (signal is None) != (label in ("blocked", "changed")):
                raise ValueError("unknown outcome")
        elif label != intent.kind or keys or path:
            raise ValueError("cannot produce during a test")
        place = self.place
        page = self.page
        book = page.book
        prev = book.switches.get(intent.key)
        old = prev.choices.bit_count() if prev else 0
        lost = book.learn(intent.key, intent.mask, signal, tick)
        observed = book.switches[intent.key]
        removed = 0
        if intent.kind in TRIALS:
            if intent.kind in ("review", "revisit"):
                page.inspections += 1
            else:
                page.questions += 1
                page.transfers += int(intent.kind == "split")
        else:
            self.checks += 1
            self.distance += len(keys)
            self.attempts += int(label in ("make", "changed"))
        if lost:
            size = len(page.skills)
            page.skills = {k: v for k, v in page.skills.items() if v.valid(book)}
            removed = size - len(page.skills)
            page.withdrawals += removed
            self.plan = ()
            self.offset = 0
            self.reused = False
        elif label == "make":
            self.plan = intent.route
            self.reused = intent.recall
            self.offset += 1
            if self.offset == len(self.plan):
                target = self.plan[-1]
                if self.reused:
                    page.recalled += 1
                else:
                    page.skills[target] = Skill.collect(tick, book, self.plan)
                page.trips[target] += 1
                self.request = None
                self.plan = ()
                self.offset = 0
                self.reused = False
                # Visit each room once before grouping orders. A group of three can
                # share current movement evidence, never extend its validity.
                self.place = min(ROOMS, key=lambda key: (self.pages[key].completed - 1) // batch)
        item = Entry(
            tick,
            place,
            label,
            intent.key,
            intent.mask,
            observed.lamp,
            signal is not None,
            old,
            observed.choices.bit_count(),
            intent.options,
            lost,
            removed,
            intent.route,
            intent.recall,
            keys,
            path,
            receipt,
        )
        Entry.read(item.pack(), tick, self.pages)
        self.turns += 1
        self.events = [*self.events, item][-LOG_SIZE:]
        return item

    def pack(self) -> dict[str, Any]:
        return dict(
            seed=self.seed,
            rooms={n: p.pack() for n, p in self.pages.items()},
            versions=dict(self.shifts),
            place=self.place,
            plan=list(self.plan),
            offset=self.offset,
            reused=self.reused,
            request=self.request,
            events=[e.pack() for e in self.events],
            turns=self.turns,
            distance=self.distance,
            checks=self.checks,
            attempts=self.attempts,
            focus=self.focus,
        )

    @classmethod
    def read(cls, raw: dict[str, Any], clock: int) -> Workshop:
        if (
            not isinstance(raw, dict)
            or not isinstance(raw["rooms"], dict)
            or not isinstance(raw["versions"], dict)
        ):
            raise ValueError("invalid workshop")
        if (
            set(raw["rooms"]) != set(ROOMS)
            or set(raw["versions"]) != set(ROOMS)
            or raw["place"] not in ROOMS
            or type(raw["reused"]) is not bool
            or type(raw["focus"]) is not bool
            or not isinstance(raw["plan"], list)
            or len(raw["plan"]) > COUNT
        ):
            raise ValueError("unknown room")
        out = cls(integer(raw["seed"], 2**32 - 1))
        out.pages = {k: Page.read(raw["rooms"][k], clock) for k in ROOMS}
        out.shifts = {k: integer(raw["versions"][k], clock + 1) for k in ROOMS}
        out.place = raw["place"]
        out.reused = raw["reused"]
        out.focus = raw["focus"]
        out.plan = tuple(integer(v, COUNT - 1) for v in raw["plan"])
        out.offset = integer(raw["offset"], COUNT - 1)
        out.turns = integer(raw["turns"], clock)
        out.distance = integer(raw["distance"], clock)
        out.checks = integer(raw["checks"], out.turns)
        out.attempts = integer(raw["attempts"], out.checks)
        if raw["request"] is not None:
            out.request = integer(raw["request"], COUNT - 1)
        if (
            out.turns != sum(p.inspections + p.questions for p in out.pages.values()) + out.checks
            or out.total > out.attempts
            or out.distance > 8 * out.checks
            or len(raw["events"]) != min(LOG_SIZE, out.turns)
        ):
            raise ValueError("workshop counter")
        out.events = [Entry.read(row, clock, out.pages) for row in raw["events"]]
        if any(a.when >= b.when for a, b in zip(out.events, out.events[1:], strict=False)):
            raise ValueError("invalid sequence")
        if out.plan:
            if (
                not 0 < out.offset < len(out.plan)
                or out.page.book.chart is None
                or (out.request is not None and out.plan[-1] != out.request)
            ):
                raise ValueError("invalid partial assembly")
            Skill.collect(clock, out.page.book, out.plan)
            done = [e for e in out.events if e.kind == "make"][-out.offset :]
            if tuple(e.lamp for e in done) != out.plan[: out.offset] or any(
                e.place != out.place or e.route != out.plan or e.recall != out.reused for e in done
            ):
                raise ValueError("unverified stock")
        elif out.offset or out.reused:
            raise ValueError("invalid partial plan")
        if raw != out.pack():
            raise ValueError("workshop format")
        return out
