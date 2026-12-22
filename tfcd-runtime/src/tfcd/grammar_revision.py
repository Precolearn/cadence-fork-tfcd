"""Tentative structural analogies. Keep a separate record of what the evidence does not force."""

from __future__ import annotations

from collections import defaultdict
from copy import copy
from itertools import permutations

from .constructions import (
    HOLE,
    MAX_RULES,
    ONE,
    Answer,
    Case,
    Limit,
    Rule,
    Syntax,
    Text,
    agree,
    chart,
    latent,
    observed,
    segment,
)


def inseparable(g: Syntax) -> dict[Text, tuple[Text, ...]]:
    """A token may share an action with a strictly more frequent companion in every example."""
    exposure: dict[Text, set[int]] = defaultdict(set)
    for i, x in enumerate(g.facts):
        for w in x:
            exposure[(w,)].add(i)
    suspect = {}
    for u, v in g.atoms.items():
        if v.inferred:
            common = tuple(
                sorted(
                    k for k, z in g.atoms.items() if v.result == z.result and exposure[u] < exposure[k]
                )
            )
            if common:
                suspect[u] = common
    return suspect


def attest(forms: dict[Text, Rule], candidate: Rule) -> set[tuple[Text, Text]]:
    """Omit one argument from a pair if a separately observed identity can take its place."""
    if candidate.bindings != 1 or len(candidate.options) != 1 or candidate.frame.count(HOLE) != 1:
        return set()
    derivations = set()
    for simple in forms.values():
        if simple.frame.count(HOLE) != 1 or simple.options != ((0,),) or not simple.supported:
            continue
        for multiple in forms.values():
            if multiple.frame.count(HOLE) != 2 or len(multiple.options) != 1 or not multiple.supported:
                continue
            first = multiple.frame.index(HOLE)
            last = multiple.frame.index(HOLE, first + 1)
            for arg, slot in enumerate((first, last)):
                if (arg == 0 and simple.frame[-1] != HOLE) or (arg == 1 and simple.frame[0] != HOLE):
                    continue
                prefix = tuple(w for w in simple.frame if w)
                f = multiple.frame[:slot] + prefix + multiple.frame[slot + 1 :]
                p = tuple(0 for a in multiple.options[0] if a != arg)
                if f == candidate.frame and p == candidate.options[0]:
                    derivations.add((simple.frame, multiple.frame))
    return derivations


def parallels(forms: dict[Text, Rule], before: set[tuple[Text, Text]]) -> set[tuple[Text, Text]]:
    """Two powers with the same affix position share a comparison only through a common third rule."""
    groups: dict[tuple[bool, ...], list[Text]] = defaultdict(list)
    scope: dict[Text, set[Text]] = defaultdict(set)
    for r in forms.values():
        if r.frame.count(HOLE) == 1 and len(r.options) == 1 and len(r.options[0]) >= 2 and r.supported:
            groups[tuple(x == HOLE for x in r.frame)].append(r.frame)
    for x, y in before:
        scope[x].add(y)
    guesses: set[tuple[Text, Text]] = set()
    for group in groups.values():
        for a, b in permutations(group, 2):
            if scope[a] & scope[b]:
                for y in scope[b] - scope[a]:
                    if y not in group and (y, a) not in before:
                        guesses.add((a, y))
    return {(x, y) for x, y in guesses if (y, x) not in guesses}


def recut(g: Syntax, removal: dict[Text, tuple[Text, ...]]) -> tuple[list[Case], dict[Text, Rule]]:
    """Reconsider affected strings. Discard old evidence that used a removed binding."""
    atoms = {w: v for w, v in g.atoms.items() if w not in removal}
    retained = {
        k: r
        for k, r in g.rules.items()
        if not any((w,) in removal for words in r.examples for w in words)
    }
    rows = []
    grouped: dict[Text, list[Case]] = defaultdict(list)
    for x, y in g.facts.items():
        s = segment(x, atoms, 1)
        if s and s.units and s.frame != ONE:
            case = Case(x, s, y)
            rows.append(case)
            if len(s.units) <= 2:
                grouped[s.frame].append(case)
    seeds = tuple(
        r
        for r in retained.values()
        if r.supported
        and len(r.frame) == r.frame.count(HOLE) + 1
        and (r.frame.count(HOLE) == 1 or len(r.options[0]) == 2)
    )
    for k, more in latent(rows, grouped, seeds).items():
        grouped[k].extend(more)
    candidates = {}
    for k in sorted(grouped, key=lambda f: (len(f), f)):
        if k in retained:
            continue
        r = agree(k, grouped[k])
        if not r.options:
            continue
        simpler = chart(k, tuple(retained.values()), set())
        if simpler and all(any(t.fits(v.surface.units, v.target) for t in simpler) for v in grouped[k]):
            continue
        if r.supported:
            if len(retained) >= MAX_RULES:
                raise Limit
            retained[k] = r
        else:
            candidates[k] = r
    g.atoms = atoms
    g.rules = retained
    return rows, candidates


def alternative(g: Syntax) -> Syntax:
    out = copy(g)
    out.cache = {}
    return out


def minimize(rules: dict[Text, Rule], protected: set[Text]) -> dict[Text, Rule]:
    """A restored short phrase can make a longer rule redundant, regardless of word values."""
    chosen: dict[Text, Rule] = {}
    for k in sorted(rules, key=lambda f: (len(f), f)):
        r = rules[k]
        if k not in protected:
            plans = chart(k, tuple(chosen.values()), set())
            if set(r.options) <= {p.indices for p in plans}:
                continue
        chosen[k] = r
    return chosen


class Revision:
    """If a structural extrapolation loses a confirmed answer, retain the original learner."""

    def __init__(self, g: Syntax, *, repair: bool = True, project: bool = True, extend: bool = True):
        self.original = g
        self.language = g
        self.removed: dict[Text, tuple[Text, ...]] = {}
        self.projections: dict[Text, set[tuple[Text, Text]]] = {}
        self.extra: set[tuple[Text, Text]] = set()
        self.outcome = "unchanged"
        if g.excess or g.contradict:
            return
        trial = alternative(g)
        if repair:
            if g.longest > 1:
                raise ValueError("resegmentation needs individual input tokens")
            self.removed = inseparable(g)
        if self.removed:
            try:
                rows, candidates = recut(trial, self.removed)
            except Limit:
                self.outcome = "limit"
                return
            if project:
                for k, r in candidates.items():
                    if edges := attest(trial.rules, r):
                        if len(trial.rules) >= MAX_RULES:
                            self.outcome = "limit"
                            return
                        self.projections[k] = edges
                        trial.rules[k] = r
                if self.projections:
                    protected = set(self.projections)
                    for witnesses in self.projections.values():
                        for a, b in witnesses:
                            protected.update((a, b))
                    try:
                        trial.rules = minimize(trial.rules, protected)
                    except Limit:
                        self.outcome = "limit"
                        return
            trial.before = observed(tuple(trial.rules.values()), rows)
        if extend:
            self.extra = parallels(trial.rules, trial.before)
            trial.before = trial.before | self.extra
        if not self.extra and not self.removed:
            return
        for text, target in g.facts.items():
            new = trial.interpret(text, recall=False).output
            if new != target and (new or g.interpret(text, recall=False).output == target):
                self.outcome = "contradiction"
                return
        self.language = trial
        self.outcome = "adopted"

    def read(self, x: Text) -> Answer:
        return self.language.interpret(x)
