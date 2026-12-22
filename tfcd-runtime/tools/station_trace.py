"""Trace actual durable writes, independently replay the embodiment and verify local evidence."""

import hashlib
import json
import struct
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from tfcd.artifacts import digest
from tfcd.journal import MAX_RECORD, Record
from tfcd.life import Mind
from tfcd.materials import explain
from tfcd.recipes import SLOTS
from tfcd.seasons import season
from tfcd.trace import ensure
from tfcd.workrooms import ROOMS
from tfcd.workshop import Workshop
from tfcd.worlds import Plant

ROOT = Path(__file__).resolve().parents[1]
LENGTH = struct.Struct("<I")
SOURCE = (
    "induction",
    "worlds",
    "intervention",
    "continuity",
    "journal",
    "materials",
    "recipes",
    "relations",
    "seasons",
    "workrooms",
    "workshop",
    "stations",
)
BLANK = Record(0, 0, 0, bytes(32), b"")


def sources(*extra):
    files = [f"src/tfcd/{s}.py" for s in SOURCE] + ["tools/station_trace.py", *extra]
    return {key: digest(ROOT / key) for key in files}


def runtime():
    # The lab entry point may get new pages after collection. Preserve a copy
    # of the version that ran; do not silently claim that later versions ran.
    return {
        k: digest(ROOT / k) for k in ("src/tfcd/life.py", "src/tfcd/lab.py", "src/tfcd/libtfcd_ans.so")
    }


def canonical(value):
    return (
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
        + b"\n"
    )


class Tap:
    """A proxy for a live Journal. Only committed bytes are exposed."""

    def __init__(self, owner):
        self.owner = owner
        self.buffer = []

    @property
    def current(self):
        return self.owner.current

    def reserve(self, *args, **kw):
        result = self.owner.reserve(*args, **kw)
        self.buffer.append(self.current)
        return result

    def publish(self, *args, **kw):
        result = self.owner.publish(*args, **kw)
        self.buffer.append(self.current)
        return result

    def dump(self, file):
        file.write(bytes([len(self.buffer)]))
        for row in self.buffer:
            data = row.encode()
            file.write(LENGTH.pack(len(data)))
            file.write(data)
        self.buffer.clear()


def extract(file):
    data = file.read(1)
    ensure(data and 1 <= data[0] <= 5, "invalid or missing decision")
    rows = []
    for _ in range(data[0]):
        n = LENGTH.unpack(file.read(LENGTH.size))[0]
        ensure(0 < n <= MAX_RECORD, "unbounded storage")
        rows.append(Record.decode(file.read(n)))
    return rows


def require_memory(record):
    return Mind.recover(SimpleNamespace(current=record))


def position(data, where):
    return tuple(data["position"].get(where, ()))


@lru_cache(maxsize=1024)
def alternatives(site):
    """Independent closure with each material forbidden, using simulator results only."""
    found = {}
    for missing in (-1, *SLOTS):
        seen = {0}
        for depth in range(9):
            for lamp in SLOTS:
                if any(mask & (1 << lamp) for mask in seen):
                    found.setdefault((missing, lamp), depth)
            if depth == 8:
                break
            seen = seen | {
                mask | (1 << light.lamp)
                for mask in seen
                for port in SLOTS
                if (light := site.sample(port, mask)) and light.lamp != missing
            }
    return found


def assess(page, site):
    counts = Counter()
    target = alternatives(site)
    for excluded, goal in ((bad, aim) for bad in (-1, *SLOTS) for aim in SLOTS if bad != aim):
        blocked = 0 if excluded == -1 else 1 << excluded
        fact = target.get((excluded, goal))
        answer, route = explain(page.book, goal, blocked=blocked)
        if answer == "unknown":
            ensure(route is None, "unsupported chain")
            verdict = "abstain"
        elif answer == "no":
            ensure(route is None, "negative path")
            verdict = "correct" if fact is None else "false_no"
        else:
            ensure(answer == "yes" and route and route.steps[-1] == goal, "unclear verdict")
            stock = 0
            clean = True
            for lamp in route.steps:
                key = page.book.at(lamp).key
                actual = site.sample(key, stock)
                if lamp == excluded or not actual or actual.lamp != lamp or stock & (1 << lamp):
                    clean = False
                    break
                stock |= 1 << lamp
            if not clean:
                verdict = "false_yes"
            else:
                ensure(fact is not None and fact <= len(route.steps), "invalid oracle")
                verdict = "correct" if fact == len(route.steps) else "longer"
        counts[verdict] += 1
    ensure(sum(counts.values()) == 64, "missing hypothetical")
    return counts


def q95(values):
    values = sorted(values)
    if not values:
        return None
    return dict(
        n=len(values),
        total=sum(values),
        low=values[0],
        p50=values[(len(values) - 1) // 2],
        p95=values[(95 * len(values) - 1) // 100],
        p999=values[(999 * len(values) - 1) // 1000],
        high=values[-1],
    )


def truth(chart, site):
    if chart is None:
        return None
    # Compare with every simulator outcome outside the intervention loop.
    return equals(chart, site)


@lru_cache(maxsize=4096)
def equals(chart, site):
    from tfcd.recipes import ACCEPT

    bad = []
    for key, flash in enumerate(site.ports):
        lamp = flash.lamp
        if any(bool(ACCEPT[m] >> chart[lamp] & 1) != bool(site.sample(key, m)) for m in range(256)):
            bad.append(lamp)
    return tuple(sorted(bad))


class Reader:
    """Offline replay. The prediction/plan may use only the previously reconstructed book."""

    def __init__(self, seed, focus=False, batch=3, exact=True):
        self.seed = seed
        self.book = Workshop(seed, focus=focus)
        self.worlds = {key: Plant(key, seed) for key in ROOMS}
        self.batch = batch
        self.exact = exact
        self.last = BLANK
        self.doc = {"position": {}}
        self.live = None
        self.budget = 0
        self.decisions = 0
        self.labels = Counter()
        self.orders = {name: [] for name in ROOMS}
        self.changes = Counter()
        self.peak = 0
        self.oriented = []
        self.moves = []
        self.durable = 0
        self.incomplete = 0
        self.restored = 0
        self.loaded_partial = 0
        self.made = 0
        self.offered = 0
        self.spared = 0

    def restore(self, digest_):
        ensure(self.last.digest == digest_, "different resumed memory")
        state = require_memory(self.last)
        ensure(not state.live and state.trial_budget == 0, "borrowed motor authority")
        if self.last.tick:
            ensure(state.workshop == self.book, "reboot changed premises")
            self.restored += 1
            self.loaded_partial += int(bool(self.book.plan))
        self.live = None
        self.budget = 0

    def visit(self, rec):
        before = self.last
        ensure(
            rec.parent.hex() == before.digest and rec.generation == before.generation + 1,
            "broken receipt link",
        )
        self.peak = max(self.peak, len(rec.data))
        self.durable += len(rec.encode())
        self.last = rec
        self.doc = json.loads(rec.data) if rec.data else {"position": {}}
        ensure(self.doc.get("clock", 0) == rec.tick, "wrong stored clock")

    def admin(self, record, place=None):
        before = self.last
        if place:
            self.book.shifts[place] += 1
            self.changes[place] += 1
        else:
            ensure(before == BLANK, "configuration after first step")
        self.visit(record)
        ensure(
            record.tick == before.tick + 1 and record.reserved == before.reserved, "shift advanced motor"
        )
        ensure(require_memory(record).workshop == self.book, "shift changed belief")

    def check(self, rows, oriented, remaining, ready, *, strict=False):
        self.decisions += 1
        previous = self.last
        work = self.book
        plan = work.choose()
        place = work.place
        site = season(work.seed, place, work.shifts[place])
        key = plan.key
        if oriented:
            ensure(plan.kind == "make" and 1 <= oriented <= 1800, "unexpected calibration")
            reserve = rows.pop(0)
            teach = rows.pop(0)
            ensure(
                reserve.data == previous.data
                and reserve.tick == previous.tick
                and reserve.reserved == previous.reserved + 1800,
                "changed reservation",
            )
            self.visit(reserve)
            ensure(
                teach.tick == reserve.tick + oriented and teach.reserved == reserve.reserved,
                "invalid study interval",
            )
            self.visit(teach)
            ensure(self.doc["workshop"] == work.pack(), "training changed assembly")
            if strict:
                require_memory(teach)
            self.oriented.append(oriented)
            if not rows:
                self.incomplete += 1
                self.budget = 0
                self.live = None
                ensure(not remaining and not ready, "incomplete study")
                return None
            self.live = place
            self.budget = 16
        ensure(len(rows) == 1, "unexplained commits")
        before = self.last
        start = position(self.doc, place)
        self.visit(rows[0])
        current = self.last
        ensure(current.reserved == before.reserved, "wrong reservation cursor")
        note = self.doc["workshop"]
        raw = note["events"][-1]
        kind = raw[2]
        moves = tuple(raw[14])
        path = tuple(tuple(p) for p in raw[15])
        observed = site.sample(key, plan.mask)
        ensure(
            current.tick == before.tick + len(moves) + 1 and raw[16] == before.digest, "impossible timing"
        )
        if plan.kind == "make":
            self.offered += 1
            ensure(
                self.live == place and self.budget > 0 and len(moves) <= self.budget,
                "depleted movement credit",
            )
            ensure(self.exact or self.budget >= 8, "unexpected short budget")
            if not oriented and self.budget < 8:
                self.spared += 1
            if observed is None:
                ensure(kind == "blocked" and not path and not moves, "moved after failed test")
                ensure(position(self.doc, place) == start, "teleported while blocked")
            else:
                ensure(kind == "make" and path and path[0] == start, "missing preflight or start")
                world = self.worlds[place]
                for j, (a, b, k) in enumerate(zip(path[:-1], path[1:], moves, strict=True)):
                    ensure(world.transition(a, k) == b and a != b, "incorrect simulator path")
                    index = j - len(moves)
                    ensure(
                        self.doc["history"][index] == [before.tick + 1 + j, place, list(a), k, list(b)],
                        "wrong motor history",
                    )
                ensure(path[-1] == position(self.doc, place) == site.sites[key], "wrong destination")
                ensure(observed == site.operate(key, plan.mask, path[-1]), "unearned inventory")
                self.made += 1
                self.moves.append(len(moves))
                self.budget -= len(moves)
        else:
            ensure(not moves and not path and kind == plan.kind, "test moved")
            ensure(position(self.doc, place) == start, "teleported in test")
        ensure(remaining == self.budget and ready == self.live, "wrong transient budget")
        prior_total = work.total
        event = work.notice(
            plan,
            observed,
            current.tick,
            before.digest,
            outcome=kind,
            keys=moves,
            path=path,
            batch=self.batch,
        )
        ensure(work.pack() == note and event.pack() == raw, "replayed book differs")
        self.labels[event.kind] += 1
        if event.delivered:
            self.orders[place].append([event.lamp, list(event.route)])
        ensure(work.total == prior_total + int(event.delivered), "goal count")
        if strict:
            require_memory(current)
        return event

    def stats(self):
        w = self.book
        ensure(require_memory(self.last).workshop == w, "last memory")
        ensure(
            w.turns + self.incomplete == self.decisions
            and self.last.reserved == 1800 * len(self.oriented)
            and sum(self.moves) == w.distance
            and self.made == w.attempts
            and self.offered == w.checks,
            "accounting",
        )
        return dict(
            decisions=self.decisions,
            turns=w.turns,
            tasks=w.total,
            learned=[len(p.skills) for p in w.pages.values()],
            recall=sum(p.recalled for p in w.pages.values()),
            requests=sum(p.questions for p in w.pages.values()),
            inspections=sum(p.inspections for p in w.pages.values()),
            withdrawn=sum(p.withdrawals for p in w.pages.values()),
            revisions=sum(s.epoch for p in w.pages.values() for s in p.book.switches.values()),
            labels=dict(self.labels),
            walk=q95(self.moves),
            orientation=q95(self.oriented),
            reserved=self.last.reserved,
            delivered={k: len(v) for k, v in self.orders.items()},
            orders=hashlib.sha256(canonical(self.orders)).hexdigest(),
            incomplete=self.incomplete,
            restored=self.restored,
            partial=self.loaded_partial,
            short=self.spared,
            peak=self.peak,
            durable=self.durable,
            writes=self.last.generation,
            end=self.last.digest,
        )
