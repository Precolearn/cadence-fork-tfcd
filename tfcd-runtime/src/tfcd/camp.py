"""Compact, replay-checked memory of the forager's completed simulation visits."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from .comparisons import Pair, unpack
from .habitat import GAIN, INITIAL, MAX_LEVEL, RESERVE, SUN, Decision, Preference, number, split
from .induction import point
from .invention import ANY, formula, indices
from .orchard import SOURCES, UNITS, Site, room
from .worlds import NAMES, SIZE

HISTORY = 12
MOTIVES = ("隨機抽取", "優先走短路", "查清分歧", "保留資源", "依先前經驗補給")


def replenish(level: int, steps: int, gain: int) -> tuple[int, int]:
    result = level - 3 - steps + gain
    return min(MAX_LEVEL, result), max(0, result - MAX_LEVEL)


def preview(mask: int) -> list[str]:
    remaining = indices(mask)
    return [formula(i) for _, i in zip(range(3), remaining, strict=False)]


@dataclass(frozen=True)
class Visit:
    turn: int
    tick: int
    choice: Decision
    pair: Pair
    destinations: tuple[Site, Site]
    before: int
    intake: int
    known: int
    after_count: int
    switched: bool

    @property
    def selected(self) -> Site:
        return self.destinations[self.choice.side - 1]

    @property
    def after(self) -> int:
        return replenish(self.before, len(self.selected.keys), self.intake)[0]

    def pack(self) -> list[Any]:
        d = self.choice
        return [
            self.turn,
            self.tick,
            [d.option, d.side, list(d.votes), f"{d.focus:x}", d.motive, d.examined, d.dense],
            list(self.pair.pack()),
            [[list(s.keys), [list(x) for x in s.path]] for s in self.destinations],
            self.before,
            self.intake,
            self.known,
            self.after_count,
            self.switched,
        ]

    @classmethod
    def read(cls, raw: object) -> Visit:
        if not isinstance(raw, list) or len(raw) != 10:
            raise ValueError("bad foraging receipt")
        turn, tick, c, curves, routes, before, intake, known, after, change = raw
        if not isinstance(c, list) or len(c) != 7 or not isinstance(curves, list) or len(curves) != 2:
            raise ValueError("bad foraging choice")
        pair = Pair(unpack(curves[0]), unpack(curves[1]))
        option, side, tally, bits, motive, looked, dense = c
        if not isinstance(bits, str) or not 1 <= len(bits) <= 308 or motive not in MOTIVES:
            raise ValueError("bad foraging votes")
        focus = number(int(bits, 16), 1, ANY)
        a, b, d = split(pair, focus)
        votes = (a.bit_count(), b.bit_count(), d.bit_count())
        if tally != list(votes) or any(type(v) is not int for v in tally):
            raise ValueError("preference disagrees with frozen votes")
        number(looked, 1, 4)
        decision = Decision(
            number(option, 0, 3),
            number(side, 1, 2),
            votes,
            focus,
            motive,
            looked,
            number(dense, 0, looked),
        )
        if not isinstance(routes, list) or len(routes) != 2:
            raise ValueError("missing foraging paths")
        sites = []
        for r in routes:
            if (
                not isinstance(r, list)
                or len(r) != 2
                or not isinstance(r[0], list)
                or not 1 <= len(r[0]) <= 8
                or not isinstance(r[1], list)
                or len(r[1]) != len(r[0]) + 1
            ):
                raise ValueError("bad foraging path")
            keys = tuple(number(k, 0, 3) for k in r[0])
            path = tuple(point(x, SIZE) for x in r[1])
            if len(set(path)) != len(path):
                raise ValueError("repeated route state")
            sites.append(Site(path[-1], keys, path))
        if (
            sites[0].goal == sites[1].goal
            or sites[0].path[0] != sites[1].path[0]
            or number(intake) not in GAIN
            or type(change) is not bool
        ):
            raise ValueError("bad foraging geometry")
        visit = cls(
            number(turn, 1),
            number(tick, 1),
            decision,
            pair,
            (sites[0], sites[1]),
            number(before, RESERVE, MAX_LEVEL),
            intake,
            number(known, 0, turn),
            number(after, 1, ANY.bit_count()),
            change,
        )
        if visit.pack() != raw:
            raise ValueError("noncanonical foraging receipt")
        return visit

    def show(self) -> dict[str, Any]:
        d = self.choice
        place = room(self.turn - 1)
        site = self.selected
        took = len(site.keys)
        other = len(self.destinations[2 - d.side].keys)
        n = d.focus.bit_count()
        ties, left, right = d.votes
        where = ("甲", "乙")[d.side - 1]
        summary = (
            f"先看 {d.examined} 對訊號。{n} 種寫法中，{left} 種選甲、{right} 種選乙、{ties} 種打平。"
        )
        plan = f"選第 {d.option + 1} 對的{where}站。走 {took} 步，另一站要 {other} 步。"
        result = f"抵達後得到 {self.intake} 點。"
        if self.switched:
            result += "與所有目前的解釋衝突，改從這筆經驗重新學。"
        else:
            result += f"更新後還有 {self.after_count} 種寫法。"
        return dict(
            turn=self.turn,
            tick=self.tick,
            room=place,
            world=NAMES[place],
            source=SOURCES[place],
            unit=UNITS[place],
            values=[self.pair.left, self.pair.right],
            option=d.option + 1,
            side=d.side,
            goals=[s.goal for s in self.destinations],
            path=site.path,
            keys=site.keys,
            alternative=self.destinations[2 - d.side].path,
            motive=d.motive,
            examined=d.examined,
            votes=d.votes,
            forecast=n,
            unanimous=d.consensus,
            before=self.before,
            charge=self.intake,
            cost=took + 3,
            after=self.after,
            recall=self.known,
            after_count=self.after_count,
            switched=self.switched,
            sample=d.example,
            summary=summary,
            decision=plan,
            outcome=result,
        )


@dataclass(frozen=True)
class Camp:
    seed: int
    preference: Preference = field(default_factory=Preference)
    turn: int = 0
    level: int = INITIAL
    rests: int = 0
    total: int = 0
    spent: int = 0
    spill: int = 0
    hits: int = 0
    ties: int = 0
    examined: int = 0
    dense: int = 0
    recalls: int = 0
    shift: int = 0
    visits: tuple[Visit, ...] = ()

    def rest(self) -> Camp:
        if self.level >= RESERVE:
            raise ValueError("not resting")
        return replace(self, level=self.level + SUN, rests=self.rests + 1)

    def finish(
        self,
        decision: Decision,
        pair: Pair,
        goals: tuple[Site, Site],
        tick: int,
        gain: int,
        policy: str = "active",
    ) -> Camp:
        if self.level < RESERVE or (self.visits and tick <= self.visits[-1].tick):
            raise ValueError("stale or depleted visit")
        number(tick, 1)
        effort = 3 + len(goals[decision.side - 1].keys)
        level, spill = replenish(self.level, effort - 3, gain)
        prior = self.preference
        current = prior.observe(pair, decision.side, gain, self.turn + 1, policy=policy)
        recall = prior.recall() if policy not in ("forget", "local") else None
        event = Visit(
            self.turn + 1,
            tick,
            decision,
            pair,
            goals,
            self.level,
            gain,
            recall.serial if recall else 0,
            current.active.mask.bit_count(),
            current.changes > prior.changes,
        )
        return replace(
            self,
            turn=self.turn + 1,
            level=level,
            preference=current,
            total=self.total + gain,
            spent=self.spent + effort,
            spill=self.spill + spill,
            hits=self.hits + int(gain == 10),
            ties=self.ties + int(gain == 4),
            examined=self.examined + decision.examined,
            dense=self.dense + decision.dense,
            recalls=self.recalls + int(recall is not None),
            visits=(*self.visits, event)[-HISTORY:],
        )

    def pack(self) -> list[Any]:
        return [
            [
                self.seed,
                self.turn,
                self.level,
                self.rests,
                self.total,
                self.spent,
                self.spill,
                self.hits,
                self.ties,
                self.examined,
                self.dense,
                self.recalls,
                self.shift,
            ],
            self.preference.pack(),
            [v.pack() for v in self.visits],
        ]

    @classmethod
    def read(cls, raw: object, tick: int) -> Camp:
        if (
            not isinstance(raw, list)
            or len(raw) != 3
            or not isinstance(raw[0], list)
            or len(raw[0]) != 13
            or not isinstance(raw[2], list)
        ):
            raise ValueError("invalid foraging memory")
        seed, turn, level, rests, total, spent, spill, hits, ties, examined, dense, recalls, shift = map(
            number, raw[0]
        )
        if (
            seed >= 2**32
            or shift > tick
            or not 1 <= level <= MAX_LEVEL
            or turn > tick
            or total != 10 * hits + 4 * ties
            or hits + ties > turn
            or not turn <= examined <= turn * 4
            or dense > examined
            or recalls > turn
            or not 4 * turn <= spent <= 11 * turn
            or rests > 3 * turn
            or spill > total
            or INITIAL + total + SUN * rests != spent + spill + level
            or len(raw[2]) != min(turn, HISTORY)
        ):
            raise ValueError("foraging resource totals do not balance")
        pref = Preference.read(raw[1], turn)
        visits = tuple(Visit.read(r) for r in raw[2])
        prior = 0
        spent_here = spill_here = rests_here = 0
        fuel = INITIAL if turn <= HISTORY else None
        for visit, count in zip(visits, range(turn - len(visits) + 1, turn + 1), strict=True):
            steps = len(visit.selected.keys)
            if (
                visit.turn != count
                or not prior + steps <= visit.tick <= tick
                or visit.known > pref.serial
            ):
                raise ValueError("unexpected visit chronology")
            if len(visit.pair.left) != (25 if room(visit.turn - 1) == "track" else 41):
                raise ValueError("unexpected signal length")
            spent_here += 3 + steps
            spill_here += replenish(visit.before, steps, visit.intake)[1]
            if fuel is not None:
                while fuel < RESERVE:
                    fuel += SUN
                    rests_here += 1
                if visit.before != fuel:
                    raise ValueError("unexpected balance before a visit")
            fuel = visit.after
            prior = visit.tick
        if fuel is not None:
            while fuel < level and fuel < RESERVE:
                fuel += SUN
                rests_here += 1
            if fuel != level:
                raise ValueError("unexpected saved balance")
        older = turn - len(visits)
        tests_here = sum(v.choice.examined for v in visits)
        dense_here = sum(v.choice.dense for v in visits)
        full_here = sum(v.intake == 10 for v in visits)
        ties_here = sum(v.intake == 4 for v in visits)
        if not (
            0 <= hits - full_here <= older
            and 0 <= ties - ties_here <= older - (hits - full_here)
            and 4 * older <= spent - spent_here <= 11 * older
            and 0 <= spill - spill_here <= 6 * older
            and older <= examined - tests_here <= 4 * older
            and 0 <= dense - dense_here <= examined - tests_here
            and 0 <= recalls - sum(bool(v.known) for v in visits) <= older
            and 0 <= rests - rests_here <= (3 * (older + 1) if older else 0)
            and sum(len(v.selected.keys) for v in visits) + older + rests + shift <= tick
        ):
            raise ValueError("foraging totals disagree with recent visits")
        if visits:
            recent = visits[-1]
            active = pref.active
            result = (
                0
                if recent.intake == GAIN[0]
                else recent.choice.side
                if recent.intake == GAIN[1]
                else 3 - recent.choice.side
            )
            if (
                not active.support
                or recent.after_count != active.mask.bit_count()
                or split(recent.pair, active.mask)[result] != active.mask
                or (recent.switched and active.support != 1)
            ):
                raise ValueError("inconsistent last hypothesis")
        return cls(
            seed,
            pref,
            turn,
            level,
            rests,
            total,
            spent,
            spill,
            hits,
            ties,
            examined,
            dense,
            recalls,
            shift,
            visits,
        )

    def view(self) -> dict[str, Any]:
        current = self.preference
        active = current.active
        memory = current.recall()
        mask = current.focus("active")
        place = room(self.turn)
        return dict(
            turn=self.turn,
            level=self.level,
            capacity=MAX_LEVEL,
            resting=self.level < RESERVE,
            rests=self.rests,
            gained=self.total,
            spent=self.spent,
            spill=self.spill,
            hits=self.hits,
            ties=self.ties,
            examined=self.examined,
            dense=self.dense,
            recalls=self.recalls,
            source=SOURCES[place],
            world=NAMES[place],
            room=place,
            changes=current.changes,
            recall=memory.serial if memory else None,
            support=active.support,
            count=active.mask.bit_count(),
            focus=mask.bit_count(),
            samples=preview(mask) if active.support else [],
            records=[
                dict(
                    id=m.serial,
                    until=m.until,
                    seen=m.idea.support,
                    possible=m.idea.mask.bit_count(),
                    samples=preview(m.idea.mask),
                )
                for m in current.memories
            ],
            last=self.visits[-1].show() if self.visits else None,
            recent=[
                dict(
                    turn=e.turn,
                    room=room(e.turn - 1),
                    charge=e.intake,
                    after=e.after,
                    cost=3 + len(e.selected.keys),
                    switched=e.switched,
                )
                for e in self.visits
            ],
        )
