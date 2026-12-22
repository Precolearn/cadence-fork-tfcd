"""A grounded instruction, evidence for its words, and a short auditable simulation log.

The language learner never trains on a light sequence. A temporary name is only a
handle for an observed order, not a new assertion about the source.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from itertools import pairwise, permutations
from typing import Any, NamedTuple, Self

from .circuit_lesson import DEFAULT, SIM, SIM_DOMAINS, Fieldbook
from .circuits import CLASSES, Reasoner
from .constructions import Answer, Syntax, Unit
from .joint_rules import Relations
from .light_route import Boundary, Proposal, Run, Sequence, execute, plan
from .living import Life, Proof, word_ok
from .patterns import POSITIONS, SHAPES
from .recall import interpret
from .rhythm import number
from .utterance import Workbook, spelling

HISTORY = 8
RECENT_GOALS = 256
TOPICS = 5


def nickname(rule: str) -> str:
    return f"序{POSITIONS[rule] + 1:03}"


class Binding(NamedTuple):
    label: str
    proof: Proof
    personal: bool

    def pack(self) -> list[Any]:
        return [self.label, self.proof.pack(), self.personal]

    @classmethod
    def read(cls, raw: list[Any], life: Life) -> Self:
        name, data, personal = raw
        proof = Proof.read(data, life.streams)
        if (
            not word_ok(name)
            or type(personal) is not bool
            or (life.named.get(name) != proof if personal else nickname(proof.rule) != name)
        ):
            raise ValueError("lost binding")
        return cls(name, proof, personal)


def vocabulary(state: Life) -> dict[str, Binding]:
    named = {w: Binding(w, p, True) for w, p in state.named.items()}
    used = {p.rule for p in state.named.values()}
    for proof in reversed(state.pages):
        label = nickname(proof.rule)
        if proof.rule not in used and label not in named:
            named[label] = Binding(label, proof, False)
            used.add(proof.rule)
    return named


def signature(book: Workbook) -> str:
    lessons = [p.pack() for p in book.lessons]
    return sha256(json.dumps(lessons, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


class Reading(NamedTuple):
    text: str
    words: tuple[str, ...]
    sources: tuple[Binding, ...]
    status: str

    @property
    def names(self) -> tuple[str, ...]:
        lookup = {binding.proof.rule: binding.label for binding in self.sources}
        return tuple(lookup[k] for k in self.words)


def decode(text: str, answer: Answer, known: dict[str, Binding]) -> Reading:
    keys = tuple(dict.fromkeys("".join(atom.word) for atom in answer.units))
    return Reading(text, answer.output, tuple(known[k] for k in keys), answer.status)


def read(book: Workbook, state: Life, text: str, sources: tuple[Binding, ...] | None = None) -> Reading:
    known = {x.label: x for x in sources} if sources is not None else vocabulary(state)
    labels = {w: b.proof for w, b in known.items()}
    q = spelling(text)
    return decode(q, interpret(book, replace(state, named=labels), q), known)


class Interpreter:
    """Build the transfer vocabulary just once when comparing active possibilities."""

    def __init__(self, book: Workbook, state: Life):
        self.known = vocabulary(state)
        self.grammar = book.taught()
        self.spoken = set(self.grammar.atoms)
        names = {
            tuple(k): Unit(tuple(k), (b.proof.rule,), len(b.proof.samples)) for k, b in self.known.items()
        }
        self.grammar.atoms = names
        self.grammar.longest = max(map(len, names), default=1)

    def understand(self, text: str) -> tuple[Reading, Answer]:
        q = spelling(text)
        if any("".join(k) in q for k in self.spoken & self.grammar.atoms.keys()):
            answer = Answer("collision", ())
        else:
            answer = self.grammar.interpret(tuple(q), recall=False)
        return decode(q, answer, self.known), answer

    def candidates(self) -> Iterator[Reading]:
        # Prefer short, different supported clauses. No hardwired repeat or join word.
        names = tuple(self.known)[:TOPICS]
        for frame, rule in self.grammar.rules.items():
            if not rule.supported:
                continue
            for assignment in permutations(names, frame.count("")):
                it = iter(assignment)
                text = "".join(token or next(it) for token in frame)
                if len(text) > 32:
                    continue
                result, _ = self.understand(text)
                if len(result.words) >= 2:
                    yield result


class Job(NamedTuple):
    phrase: Reading
    edge: Boundary
    actors: tuple[int, ...]
    proposal: Proposal


def work(phrase: Reading, b: Fieldbook, edge: Boundary) -> Job:
    if not phrase.words:
        raise ValueError("no unique interpretation")
    actors = b.bench.reasoning.options()
    return Job(phrase, edge, actors, plan(actors, phrase.words, edge))


def origin(phrase: Reading, answer: Answer, g: Syntax, book: Workbook) -> list[dict[str, Any]]:
    if not phrase.words:
        return []
    evidence = []
    seen = set()
    for tree in answer.trees:
        for _, frame in tree.patterns():
            if frame in seen:
                continue
            seen.add(frame)
            r = g.rules[frame]
            names = iter(("〈甲〉", "〈乙〉"))
            name = "".join(k or next(names) for k in frame)
            data = [
                dict(text=p.text, tick=p.tick, path=p.actual, kind=p.role)
                for p in book.lessons
                if tuple(p.text) in r.examples
            ]
            evidence.append(dict(frame=name, bindings=r.bindings, examples=data[:4]))
    return evidence


class Support(NamedTuple):
    rounds: int
    tests: int
    tables: Relations
    arm: Reasoner

    @classmethod
    def snapshot(cls, f: Fieldbook) -> Self:
        p = f.pages[SIM]
        return cls(p.rounds, f.bench.trials, deepcopy(p.joint.rules), deepcopy(f.bench.reasoning))

    def pack(self) -> list[Any]:
        return [self.rounds, self.tests, self.tables.pack(), self.arm.pack()]

    @classmethod
    def read(cls, raw: list[Any], field: Fieldbook) -> Self:
        n, tables_tested, tables, reasoning = raw
        page = field.pages[SIM]
        number(n, page.rounds)
        number(tables_tested, field.bench.trials)
        ledger: dict[int, int] = {}
        theory = Relations.read(tables, n, ledger)
        blocks = set()
        counts = page.observations[:]
        for instant, value in ledger.items():
            counts[value] -= 1
            if instant % 3 != 2 or (instant - 1) // 12 in blocks:
                raise ValueError("impossible historical witnesses")
            blocks.add((instant - 1) // 12)
        if min(counts) < 0:
            raise ValueError("unsourced experiment")
        arm = Reasoner.read(reasoning, theory, n)
        if not arm.options() or len(arm.tests) > tables_tested:
            raise ValueError("no effect evidence")
        return cls(n, tables_tested, theory, arm)


class Attempt(NamedTuple):
    tick: int
    prefix: str
    phrase: Reading
    edge: Boundary
    evidence: Support
    path: Sequence
    actual: Run
    automatic: bool
    switches: int

    def pack(self) -> list[Any]:
        return [
            self.tick,
            self.prefix,
            self.phrase.text,
            [x.pack() for x in self.phrase.sources],
            list(self.phrase.words),
            list(self.edge),
            self.evidence.pack(),
            list(self.path.keys),
            list(self.path.states),
            list(self.actual.states),
            self.actual.status,
            self.automatic,
            self.switches,
        ]

    def blocked(self, f: Fieldbook) -> bool:
        return self.actual.status != "done" and self.evidence.tests >= f.bench.trials

    @classmethod
    def read(cls, raw: list[Any], clock: int, book: Workbook, life: Life, field: Fieldbook) -> Self:
        t, stamp, text, raw_names, words, bounds, data, keys, states, real, decision, auto, changes = raw
        if not number(t, clock) or type(auto) is not bool or not 1 <= len(raw_names) <= 8:
            raise ValueError("incorrect transfer summary")
        known = tuple(Binding.read(x, life) for x in raw_names)
        prefix = Workbook(tuple(p for p in book.lessons if p.tick < t))
        if signature(prefix) != stamp:
            raise ValueError("unknown instruction sources")
        phrase = read(prefix, life, text, known)
        if not phrase.words or list(phrase.words) != words or phrase.sources != known:
            raise ValueError("different program")
        edge = Boundary.read(bounds)
        source = Support.read(data, field)
        planned = plan(source.arm.options(), phrase.words, edge).common.first
        if not planned or planned != Sequence(
            tuple(number(k, 2) for k in keys), tuple(number(x, 7) for x in states)
        ):
            raise ValueError("different plan")
        run = Run(tuple(number(v, 7) for v in real), decision)
        number(changes, field.bench.controls)
        if not changes and DEFAULT not in source.arm.options():
            raise ValueError("contradiction before any change")
        return cls(t, stamp, phrase, edge, source, planned, run, auto, changes)


def reachable(prior: int, current: int, n: int) -> bool:
    """A switch cycles the output or complements the table. Cycles of length 2 or 3 cost no net change."""
    rotations = (current // 16 - prior // 16) % 3
    inversions = int(current % 16 != prior % 16)
    extra = n - rotations - inversions
    return extra >= 0 and extra != 1


def audit_runs(episodes: tuple[Attempt, ...], field: Fieldbook) -> None:
    """Check consistency after the experiment. The planner cannot use the hidden simulator setting."""
    possible = {DEFAULT}
    switches = 0
    panel = field.bench
    for e in episodes:
        possible = {
            m
            for d in SIM_DOMAINS
            for m in CLASSES[d]
            if any(reachable(prior, m, e.switches - switches) for prior in possible)
            and execute(m, e.path) == e.actual
        }
        switches = e.switches
        if not possible:
            raise ValueError("impossible simulation transcript")
        if (
            e.evidence.rounds == field.pages[SIM].rounds
            and e.evidence.tests == panel.trials
            and e.evidence.pack() != Support.snapshot(field).pack()
        ):
            raise ValueError("inconsistent current evidence")
    if not any(reachable(m, panel.mechanism, panel.controls - switches) for m in possible):
        raise ValueError("impossible transition to the current simulator")


class Trace(NamedTuple):
    episodes: tuple[Attempt, ...] = ()
    # A bounded list of successful orders on this wiring. Used only to skip repeats.
    # Contains no names, raw demonstrations, actions, or authority to try a route.
    covered: tuple[tuple[str, ...], ...] = ()
    # One anonymous stop condition survives removal of the words or instruction.
    # The next observation of an intervention satisfies it, even if that probe
    # itself leads to suspension and a new round of passive evidence gathering.
    pending: int | None = None

    def pack(self) -> list[Any]:
        return [
            [e.pack() for e in self.episodes],
            [[POSITIONS[w] for w in row] for row in self.covered],
            self.pending,
        ]

    def push(self, entry: Attempt) -> Self:
        old = self.covered
        if self.episodes and self.episodes[-1].evidence.arm.options() != entry.evidence.arm.options():
            old = ()
        seen = tuple(v for v in old if v != entry.phrase.words)
        covered = (*seen[1 - RECENT_GOALS :], entry.phrase.words) if entry.actual.status == "done" else ()
        failed = entry.actual.status != "done"
        return type(self)(
            (*self.episodes[1 - HISTORY :], entry), covered, entry.evidence.tests if failed else None
        )

    def active(self, life: Life | None, book: Workbook, field: Fieldbook | None) -> Self:
        # Forget dependent stories along with a lesson, a personal name, or either source.
        if not field or SIM not in field.pages:
            return type(self)()
        pending = self.pending if self.pending == field.bench.trials else None
        if not life:
            return type(self)(pending=pending)
        kept = []
        for e in self.episodes:
            if e.evidence.rounds > field.pages[SIM].rounds or e.evidence.tests > field.bench.trials:
                continue
            if any(w.personal and life.named.get(w.label) != w.proof for w in e.phrase.sources):
                continue
            if signature(Workbook(tuple(p for p in book.lessons if p.tick < e.tick))) != e.prefix:
                continue
            kept.append(e)
        if len(kept) == len(self.episodes):
            return self if self.pending == pending else self._replace(pending=pending)
        kept_trace = type(self)()
        for entry in kept:
            kept_trace = kept_trace.push(entry)
        return kept_trace._replace(pending=pending)

    @classmethod
    def read(
        cls, raw: list[Any], clock: int, book: Workbook, life: Life | None, field: Fieldbook | None
    ) -> Self:
        receipts, coverage, pending = raw
        if field is None or SIM not in field.pages:
            raise ValueError("missing simulation")
        if pending is not None and number(pending) != field.bench.trials:
            raise ValueError("outdated stop condition")
        if not receipts and pending is not None and raw == [[], [], pending]:
            return cls(pending=pending)
        if life is None or not 1 <= len(receipts) <= HISTORY or len(coverage) > RECENT_GOALS:
            raise ValueError("missing inputs")
        episodes = tuple(Attempt.read(x, clock, book, life, field) for x in receipts)
        if episodes[-1].blocked(field) and pending is None:
            raise ValueError("missing stop condition")
        audit_runs(episodes, field)
        seen = tuple(tuple(SHAPES[number(i, len(SHAPES) - 1)] for i in v) for v in coverage)
        if len(set(seen)) != len(seen) or any(
            not row or sum(len(w) - 1 for w in row) > 16 for row in seen
        ):
            raise ValueError("invalid practice summary")
        for a, b in pairwise(episodes):
            if not (
                a.tick < b.tick
                and a.evidence.rounds <= b.evidence.rounds
                and a.evidence.tests <= b.evidence.tests
            ):
                raise ValueError("reordered histories")
            if a.actual.status != "done" and a.evidence.tests == b.evidence.tests:
                raise ValueError("repeated stale route")
            if (
                a.evidence.rounds == b.evidence.rounds
                and a.evidence.tests == b.evidence.tests
                and a.evidence.pack() != b.evidence.pack()
            ):
                raise ValueError("inconsistent archived evidence")
        summary = cls()
        for entry in episodes:
            summary = summary.push(entry)
        if seen[len(seen) - len(summary.covered) :] != summary.covered or (
            (
                len(episodes) < HISTORY
                or any(e.actual.status != "done" for e in episodes)
                or any(e.evidence.arm.options() != episodes[-1].evidence.arm.options() for e in episodes)
            )
            and seen != summary.covered
        ):
            raise ValueError("inconsistent practice summary")
        result = cls(episodes, seen, pending)
        if raw != result.pack():
            raise ValueError("noncanonical record")
        return result

    def attempt(
        self, job: Job, at: int, book: Workbook, life: Life, field: Fieldbook, *, auto: bool
    ) -> Self:
        if self.pending == field.bench.trials or (self.episodes and self.episodes[-1].blocked(field)):
            raise ValueError("investigate the changed result before retrying")
        phrase = read(book, life, job.phrase.text)
        current = work(phrase, field, job.edge)
        route = current.proposal.common.first
        if current != job or route is None:
            raise ValueError("changed lesson or impossible route")
        # The only point where the true simulator is allowed to act on the proposal.
        actual = execute(field.bench.mechanism, route)
        entry = Attempt(
            at,
            signature(book),
            phrase,
            job.edge,
            Support.snapshot(field),
            route,
            actual,
            auto,
            field.bench.controls,
        )
        return self.push(entry)
