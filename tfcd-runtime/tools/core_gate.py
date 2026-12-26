"""D is a research-only, non-promoting monitor. Nothing in this file selects a live answer.

Its authority is the owner's ordered record of issued work. A checkpoint may
be discarded, but losing the owner's record is a stop, never a budget reset.
An independent honest binary witness is a simulated input, not a field guarantee.
"""

from dataclasses import dataclass


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Sample:
    tick: int
    stable: int
    shadow: int
    check: bool = False
    rotate: bool = False


@dataclass(frozen=True)
class Ticket:
    owner: int
    origin: int
    generation: int
    serial: int


@dataclass(frozen=True)
class Witness:
    ticket: Ticket
    label: int


@dataclass(frozen=True)
class Receipt:
    ticket: Ticket
    correct: bool
    witness: Witness | None


@dataclass(frozen=True)
class Pending:
    sample: Sample
    generation: int
    owner: int

    @property
    def primary(self):
        return Ticket(self.owner, self.sample.tick, self.generation, 2 * self.sample.tick + 1)

    @property
    def verifier(self):
        return Ticket(self.owner, self.sample.tick, self.generation, 2 * self.sample.tick + 2)


@dataclass(frozen=True)
class Evidence:
    origin: int
    observed: int
    label: int
    generation: int


@dataclass(frozen=True)
class State:
    remaining: int
    owner: int
    tick: int = -1
    generation: int = 0
    pending: tuple[Pending, ...] = ()
    accepted: int = 0
    rejected: int = 0
    invalid_batches: int = 0
    denied: int = 0
    # These are matched samples in the current generation only.
    stable_correct: int = 0
    shadow_correct: int = 0
    candidate: Evidence | None = None

    @property
    def actual_advantage(self):
        # A shadow recommendation is never an issued disagreement.
        return 0


@dataclass(frozen=True)
class Step:
    issue: Sample
    returns: tuple[Receipt | None, ...] = ()


def bit(value):
    return type(value) is int and value in (0, 1)


def ticket_ok(ticket):
    return type(ticket) is Ticket and all(
        type(a) is int and a >= 0 for a in (ticket.owner, ticket.origin, ticket.generation, ticket.serial)
    )


def matched(returns, pending, tick):
    # Each source carries its own reference. Never attach a witness
    # to a receipt on the strength of a shared caller-supplied origin.
    if type(returns) is not tuple or len(returns) > 8:
        return False
    seen = set()
    for r in returns:
        if type(r) is not Receipt or type(r.correct) is not bool or not ticket_ok(r.ticket):
            return False
        j = r.ticket.origin
        if j in seen or j not in pending or pending[j].primary != r.ticket or tick - j < 5:
            return False
        seen.add(j)
        if r.witness is not None:
            w = r.witness
            if (
                type(w) is not Witness
                or not ticket_ok(w.ticket)
                or not bit(w.label)
                or pending[j].verifier != w.ticket
            ):
                return False
    return True


def transition(prev, step):
    require(type(step) is Step and type(step.issue) is Sample, "invalid step")
    e = step.issue
    require(
        type(e.tick) is int
        and e.tick == prev.tick + 1
        and bit(e.stable)
        and bit(e.shadow)
        and type(e.check) is bool
        and type(e.rotate) is bool,
        "invalid issue",
    )
    funded = e.check and prev.remaining >= 2
    generation = prev.generation + int(e.rotate)
    staged = prev.candidate
    if e.rotate or (staged and e.tick - staged.origin >= 8):
        staged = None
    kept = prev.accepted
    bad = prev.rejected
    stable = 0 if e.rotate else prev.stable_correct
    shadow = 0 if e.rotate else prev.shadow_correct
    open_tickets = {p.sample.tick: p for p in prev.pending}
    valid = matched(step.returns, open_tickets, e.tick)
    # A malformed return cannot suppress the stable answer, reserve
    # new credit or consume somebody else's pending receipt.
    for note in step.returns if valid else ():
        pending = open_tickets.pop(note.ticket.origin)
        source = pending.sample
        age = e.tick - source.tick
        # The verifier supplies a class independently. A single faulty
        # source either agrees on the truth or cannot cause a write.
        label = source.stable ^ int(not note.correct)
        if (
            age >= 8
            or note.witness is None
            or note.witness.label != label
            or pending.generation != generation
        ):
            bad += 1
            continue
        stable += int(source.stable == label)
        shadow += int(source.shadow == label)
        kept += 1
        if staged is None or staged.origin < source.tick:
            staged = Evidence(source.tick, e.tick, label, generation)
    for j in tuple(open_tickets):
        if e.tick - j >= 8:
            bad += 1
            del open_tickets[j]
    if funded:
        open_tickets[e.tick] = Pending(e, generation, prev.owner)
    require(len(open_tickets) <= 8, "unbounded pending work")
    return State(
        remaining=prev.remaining - 2 * int(funded),
        owner=prev.owner,
        tick=e.tick,
        generation=generation,
        pending=tuple(open_tickets.values()),
        accepted=kept,
        rejected=bad,
        invalid_batches=prev.invalid_batches + int(not valid),
        denied=prev.denied + int(e.check and not funded),
        stable_correct=stable,
        shadow_correct=shadow,
        candidate=staged,
    )


class Record:
    """Single-owner log, kept outside the replaceable candidate and its checkpoints."""

    def __init__(self, budget, *, owner):
        require(type(owner) is int and owner >= 0, "invalid owner")
        self._owner = owner
        require(type(budget) is int and 0 <= budget <= 496, "invalid budget")
        self._budget = budget
        self._entries = []
        self._head = State(budget, owner)

    @property
    def head(self):
        return self._head

    def issue(self, step):
        after = transition(self._head, step)
        # Preserve a bounded rejection marker instead of trusting mutable input.
        self._entries.append(
            step if after.invalid_batches == self._head.invalid_batches else Step(step.issue, (None,))
        )
        self._head = after
        return step.issue.stable

    def resume(self, checkpoint):
        # Recompute from the authoritative owner, not a caller's reported
        # remaining budget. A stale checkpoint cannot erase any suffix.
        fresh = State(self._budget, self._owner)
        for step in self._entries:
            fresh = transition(fresh, step)
        require(fresh == self._head and checkpoint == fresh, "missing ledger or stale checkpoint")
        return fresh


def admission(summary):
    """Study-wide blockers. There is deliberately no enable or publish operation."""
    blockers = ["seen_subjects", "independent_auditor", "qualified_hardware", "formal_acceptance"]
    for name, arm in summary["arms"].items():
        if not arm["founders"] or not arm["prefix"] or not arm["beats_or_ties_k48"]:
            blockers.append(name)
    return tuple(blockers)
