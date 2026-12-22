"""Actively compare a new unlabeled instrument to earlier walks in a simulator."""

from __future__ import annotations

from typing import NamedTuple

from .correspondence import Belief, Books, translate
from .itinerary import Itinerary, plan
from .play import BUDGET, CAPACITY, Keys, Map, Press
from .rhythm import number


class Contact(NamedTuple):
    origin: int
    key: int
    source: str
    predicted: int | None
    observed: int

    @property
    def surprise(self) -> bool:
        return self.predicted is not None and self.observed != self.predicted


class Search(NamedTuple):
    contacts: tuple[Contact, ...]
    reason: str
    belief: Belief


class Choice(NamedTuple):
    measured: Itinerary
    conditional: Itinerary
    borrowed: Keys

    @property
    def active(self) -> Itinerary | None:
        if self.measured.path is not None:
            return self.measured
        if self.conditional.avoid is None and self.conditional.path is not None:
            return self.conditional
        return None


def decide(b: Belief, words: tuple[str, ...], avoid: int | None) -> Choice:
    measured = plan(Map(b.at, list(b.evidence)), words, avoid)
    possible = plan(Map(b.at, list(b.projection())), words, avoid)
    borrowed: Keys = ()
    path = possible.path
    if path is not None:
        borrowed = tuple(
            i + 1 for i, k in enumerate(path.keys) if b.evidence[4 * path.states[i] + k] is None
        )
    return Choice(measured, possible, borrowed)


def _press(memory: Map, press: Press, key: int, forecast: int | None) -> Contact:
    old = memory.here
    known = memory.expected(old, key)
    if known is not None and known != forecast:
        raise ValueError("known fact changed")
    step = memory.act(key, press)
    source = "observed" if known is not None else "inferred" if forecast is not None else "open"
    return Contact(old, key, source, forecast, step.seen)


def survey(
    bank: Books, graph: Map, press: Press, limit: int, *, verify: bool = False, active: bool = True
) -> Search:
    """No exclusion constraints are accepted here. Stop on surprise or loss of the family."""
    number(limit, BUDGET)
    log: list[Contact] = []
    b = translate(bank, graph)
    while True:
        if graph.known == CAPACITY:
            return Search(tuple(log), "observed", b)
        if not verify and b.candidates and None not in b.projection():
            return Search(tuple(log), "predicted", b)
        if len(log) == limit:
            return Search(tuple(log), "budget", b)
        if active:
            proposal = b.probe(min(8, limit - len(log)), check=True)
            keys = proposal.keys if proposal else None
        else:
            keys = graph.frontier()
        if not keys or len(keys) > limit - len(log):
            return Search(tuple(log), "no_frontier", b)
        for k in keys:
            options = b.options(4 * graph.here + k)
            value = graph.expected(graph.here, k)
            if value is None and len(options) == 1:
                value = options[0]
            c = _press(graph, press, k, value)
            log.append(c)
            if c.surprise or (options and c.observed not in options):
                return Search(
                    tuple(log),
                    "changed" if c.source == "observed" else "rejected",
                    translate(bank, graph),
                )
        b = translate(bank, graph)


def enact(bank: Books, graph: Map, press: Press, choice: Choice) -> Search:
    """Only explicit, unconstrained simulated trials may depend on transferred edges."""
    selected = choice.active
    b = translate(bank, graph)
    if selected is None or not selected.path or decide(b, selected.words, selected.avoid) != choice:
        raise ValueError("no current admissible route")
    path = selected.path
    log = []
    for i, key in enumerate(path.keys):
        if graph.here != path.states[i]:
            raise ValueError("stale position")
        target = path.states[i + 1]
        if selected.avoid is not None and (
            graph.expected(graph.here, key) != target or target == selected.avoid
        ):
            raise ValueError("unobserved or excluded edge")
        contact = _press(graph, press, key, target)
        log.append(contact)
        if contact.surprise:
            return Search(
                tuple(log),
                "changed" if contact.source == "observed" else "rejected",
                translate(bank, graph),
            )
    return Search(tuple(log), "done", translate(bank, graph))
