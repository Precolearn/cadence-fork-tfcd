"""Learn a small transducer from strings paired with observed effects.

No operator lexicon, token order or precedence table is supplied. Frames contain one or
two holes and literal material. Their programs concatenate whole arguments, possibly
repeating them. Exact examples and derivations remain distinguishable.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cache, lru_cache
from itertools import product
from typing import NamedTuple

Text = tuple[str, ...]
Effect = tuple[str, ...]
Order = tuple[int, ...]
Example = tuple[Text, Effect]
HOLE = ""
ONE = (HOLE,)
PAIR = (HOLE, HOLE)
MAX_TEXT = 32
MAX_OUT = 64
MAX_REPEAT = 8
MAX_ORDERS = 64
MAX_RULES = 96
MAX_DERIVATIONS = 128
MAX_SEARCH = 16384


class Limit(Exception):
    """Abstain on exhaustion. Never choose from a truncated set."""


@dataclass(frozen=True, slots=True)
class Unit:
    word: Text
    result: Effect
    seen: int
    inferred: bool = False


class Surface(NamedTuple):
    frame: Text
    units: tuple[Unit, ...]

    @property
    def args(self) -> tuple[Effect, ...]:
        return tuple(u.result for u in self.units)


class Rule(NamedTuple):
    frame: Text
    options: tuple[Order, ...]
    examples: tuple[Text, ...]
    direct: int
    bindings: int

    @property
    def supported(self) -> bool:
        return self.bindings >= 2 and bool(self.options)


class Tree(NamedTuple):
    frame: Text
    order: Order
    children: tuple[Tree, ...]
    indices: Order
    span: tuple[int, int]

    def fits(self, units: tuple[Unit, ...], y: Effect) -> bool:
        if sum(len(units[i].result) for i in self.indices) != len(y):
            return False
        return self.apply(units) == y

    def patterns(self) -> Iterator[tuple[tuple[int, int], Text]]:
        if self.children:
            yield self.span, self.frame
            for child in self.children:
                yield from child.patterns()

    def apply(self, units: tuple[Unit, ...]) -> Effect:
        result = tuple(s for i in self.indices for s in units[i].result)
        if len(result) > MAX_OUT:
            raise Limit
        return result


class Answer(NamedTuple):
    status: str
    output: Effect
    options: tuple[Effect, ...] = ()
    units: tuple[Unit, ...] = ()
    trees: tuple[Tree, ...] = ()


def checked(example: Example) -> Example:
    text, result = example
    for t, n in ((text, MAX_TEXT), (result, MAX_OUT)):
        if (
            not isinstance(t, tuple)
            or not 1 <= len(t) <= n
            or any(not isinstance(w, str) or not 1 <= len(w) <= 32 for w in t)
        ):
            raise ValueError("invalid observation")
    return text, result


def expand(seq: Order, targets: tuple[Effect, ...]) -> Effect:
    return tuple(v for i in seq for v in targets[i])


def hypotheses(args: tuple[Effect, ...], target: Effect) -> set[Order]:
    """All concatenations using every argument, allowing equal and prefix-related values."""
    out: set[Order] = set()

    def visit(pos: int, seq: Order) -> None:
        if pos == len(target):
            if len(set(seq)) == len(args):
                out.add(seq)
            return
        if len(seq) == MAX_REPEAT:
            return
        for k, a in enumerate(args):
            if target[pos : pos + len(a)] == a:
                visit(pos + len(a), (*seq, k))

    visit(0, ())
    return out


def origin(examples: dict[Text, Effect], align: bool) -> dict[Text, Unit]:
    """With unsegmented writing the minimal standalone demonstrations are the lexical units."""
    units: dict[Text, Unit] = {}
    if not align:
        for text, y in sorted(examples.items(), key=lambda t: len(t[0])):
            if not any(text[i:j] in units for i in range(len(text)) for j in range(i + 1, len(text) + 1)):
                units[text] = Unit(text, y, 1)
        return units
    # An optional distributional hypothesis for pre-tokenized corpora.
    common: dict[str, set[str]] = {}
    count: dict[str, int] = defaultdict(int)
    for text, actions in examples.items():
        if len(text) == 1:
            units[text] = Unit(text, actions, 1)
        for word in set(text):
            if word in common:
                common[word].intersection_update(actions)
            else:
                common[word] = set(actions)
            count[word] += 1
    for word, shared in common.items():
        if len(shared) == 1 and count[word] >= 2 and (word,) not in examples:
            units[(word,)] = Unit((word,), tuple(shared), count[word], True)
    return units


def segment(text: Text, units: dict[Text, Unit], longest: int) -> Surface | None:
    """Overlapping independently taught atoms have no privileged tokenization."""
    frame: list[str] = []
    args: list[Unit] = []
    end = 0
    for i, s in enumerate(text):
        for j in range(i + 1, min(len(text), i + longest) + 1):
            if u := units.get(text[i:j]):
                if i < end:
                    return None
                end = j
                frame.append(HOLE)
                args.append(u)
        if i >= end:
            frame.append(s)
    return Surface(tuple(frame), tuple(args))


def spans(frame: Text, raw: Text) -> Iterator[tuple[tuple[int, int], ...]]:
    """Bind whole nonempty substrings. Empty juxtaposition can bind two lexical atoms only."""
    if frame == PAIR:
        if raw == PAIR:
            yield ((0, 1), (1, 2))
        return
    left = frame.index(HOLE)
    suffix = max(i for i, v in enumerate(frame) if v == HOLE) + 1
    right = len(raw) - (len(frame) - suffix)
    if right <= left or raw[:left] != frame[:left] or raw[right:] != frame[suffix:]:
        return
    if frame.count(HOLE) == 1:
        yield ((left, right),)
        return
    mid = frame[left + 1 : frame.index(HOLE, left + 1)]
    for k in range(left + 1, right - len(mid)):
        if raw[k : k + len(mid)] == mid:
            yield ((left, k), (k + len(mid), right))


def chart(raw: Text, rules: tuple[Rule, ...], wins: set[tuple[Text, Text]]) -> tuple[Tree, ...]:
    fuel = MAX_SEARCH

    @cache
    def solve(a: int, b: int) -> tuple[Tree, ...]:
        nonlocal fuel
        piece = raw[a:b]
        if piece == ONE:
            return (Tree(ONE, (0,), (), (raw[:a].count(HOLE),), (a, b)),)
        if HOLE not in piece:
            return ()
        trees: list[Tree] = []
        for rule in rules:
            fuel -= 1
            if fuel < 0:
                raise Limit
            for region in spans(rule.frame, piece):
                children = [solve(a + start, a + end) for start, end in region]
                for parts in product(*children):
                    for program in rule.options:
                        indices = tuple(i for h in program for i in parts[h].indices)
                        if len(trees) >= MAX_DERIVATIONS:
                            raise Limit
                        # Keep a sentinel extra index for expansions that cannot fit any allowed result.
                        trees.append(Tree(rule.frame, program, parts, indices[: MAX_OUT + 1], (a, b)))
        heads = {t.frame for t in trees}
        dropped = {k for k in heads if any((v, k) in wins for v in heads)}
        # Even a cycle on only some of the heads must not erase a disagreement.
        remaining = dropped
        while remaining:
            later = {k for k in remaining if any((v, k) in wins for v in remaining)}
            if later == remaining:
                return tuple(trees)
            remaining = later
        return tuple(t for t in trees if t.frame not in dropped)

    return solve(0, len(raw))


class Case(NamedTuple):
    text: Text
    surface: Surface
    target: Effect
    inferred: bool = False


def agree(frame: Text, rows: list[Case]) -> Rule:
    common: set[Order] | None = None
    for case in rows:
        if common is None:
            common = hypotheses(case.surface.args, case.target)
        else:
            common = {s for s in common if expand(s, case.surface.args) == case.target}
        if not common:
            break
    if common is not None and len(common) > MAX_ORDERS:
        common = set()
    return Rule(
        frame,
        tuple(sorted(common or ())),
        tuple(v.text for v in rows),
        sum(not v.inferred for v in rows),
        len({v.surface.args for v in rows}),
    )


def solve_missing(program: Order, args: tuple[Effect, ...], missing: int, y: Effect) -> Effect:
    """Solve a single unknown string by its determined length and then check every copy."""
    size = len(y) - sum(len(args[i]) for i in program)
    length, remainder = divmod(size, program.count(missing))
    if remainder or length < 1:
        return ()
    start = sum(len(args[i]) for i in program[: program.index(missing)])
    value = y[start : start + length]
    full = tuple(v if i != missing else value for i, v in enumerate(args))
    return value if expand(program, full) == y else ()


def latent(
    cases: list[Case], base: dict[Text, list[Case]], seeds: tuple[Rule, ...]
) -> dict[Text, list[Case]]:
    """Infer an unobserved single-unit phrase only if independent surrounding examples agree."""
    evidence: dict[tuple[Text, Unit], dict[Effect, list[Text]]] = defaultdict(lambda: defaultdict(list))
    for case in cases:
        surface = case.surface
        if not 1 <= len(surface.units) <= 2:
            continue
        for rule in seeds:
            if len(rule.options) != 1 or rule.frame.count(HOLE) != len(surface.units):
                continue
            for regions in spans(rule.frame, surface.frame):
                unknown = [j for j, (begin, end) in enumerate(regions) if end - begin > 1]
                if len(unknown) != 1 or any(
                    surface.frame[begin:end].count(HOLE) != 1 for begin, end in regions
                ):
                    continue
                j = unknown[0]
                begin, end = regions[j]
                frame = surface.frame[begin:end]
                if any(u.surface.units == (surface.units[j],) for u in base.get(frame, ())):
                    continue
                values = tuple(u.result if i != j else () for i, u in enumerate(surface.units))
                if value := solve_missing(rule.options[0], values, j, case.target):
                    evidence[frame, surface.units[j]][value].append(case.text)
    result: dict[Text, list[Case]] = defaultdict(list)
    for (pattern, atom), groups in evidence.items():
        if len(groups) == 1:
            y, examples = next(iter(groups.items()))
            if len(set(examples)) >= 2:
                for text in examples:
                    result[pattern].append(Case(text, Surface(pattern, (atom,)), y, True))
    return result


def observed(rules: tuple[Rule, ...], cases: list[Case]) -> set[tuple[Text, Text]]:
    """Prefer an outer operator only on uncontested demonstrations where order mattered."""
    votes: dict[tuple[Text, Text], int] = defaultdict(int)

    @lru_cache(maxsize=2048)
    def readings(frame: Text) -> tuple[Tree, ...]:
        return chart(frame, rules, set())

    for case in cases:
        try:
            options = readings(case.surface.frame)
            if len(options) < 2:
                continue
            good: list[set[tuple[tuple[int, int], Text]]] = []
            bad: dict[tuple[int, int], set[Text]] = defaultdict(set)
            for tree in options:
                if tree.fits(case.surface.units, case.target):
                    good.append(set(tree.patterns()))
                else:
                    for region, head in tree.patterns():
                        bad[region].add(head)
            if not good:
                continue
            # A repeated action can disguise an incorrect grouping. Require the same
            # span and head in every successful reading before using its scope.
            certain = set.intersection(*good)
            for comparison in {(yes, no) for pos, yes in certain for no in bad[pos] if no != yes}:
                votes[comparison] += 1
        except Limit:
            continue
    return {k for k, n in votes.items() if n >= 2 and (k[1], k[0]) not in votes}


class Syntax:
    """Refit from the retained facts. Limits and conflicting labels cannot license a guess."""

    def __init__(self, lessons: Iterable[Example], *, align: bool = False, minimum: int = 2):
        if type(minimum) is not int or minimum not in (1, 2):
            raise ValueError("expected one or two independent bindings")
        self.facts: dict[Text, Effect] = {}
        self.contradict: set[Text] = set()
        for item in lessons:
            text, y = checked(item)
            if self.facts.setdefault(text, y) != y:
                self.contradict.add(text)
        for text in self.contradict:
            self.facts.pop(text)
        self.atoms = origin(self.facts, align)
        self.longest = max(map(len, self.atoms), default=1)
        rows = []
        grouped: dict[Text, list[Case]] = defaultdict(list)
        for text, target in self.facts.items():
            surf = segment(text, self.atoms, self.longest)
            if not surf or not surf.units or surf.frame == ONE:
                continue
            case = Case(text, surf, target)
            rows.append(case)
            if len(surf.units) <= 2:
                grouped[surf.frame].append(case)
        seeds = tuple(
            r
            for k, v in grouped.items()
            if len(k) == k.count(HOLE) + 1
            and (r := agree(k, v)).supported
            and (k.count(HOLE) == 1 or len(r.options[0]) == 2)
        )
        if align:
            for k, more in latent(rows, grouped, seeds).items():
                grouped[k].extend(more)
        self.reserved: dict[Text, Rule] = {}
        self.rules: dict[Text, Rule] = {}
        self.excess = False
        for k in sorted(grouped, key=lambda p: (len(p), p)):
            r = agree(k, grouped[k])
            if len(self.rules) == MAX_RULES:
                self.excess = True
                break
            if not r.options or r.bindings < minimum:
                self.reserved[k] = r
                continue
            try:
                simpler = chart(k, tuple(self.rules.values()), set())
            except Limit:
                self.excess = True
                break
            if simpler and all(
                any(t.fits(v.surface.units, v.target) for t in simpler) for v in grouped[k]
            ):
                continue
            self.rules[k] = r
        self.before = observed(tuple(self.rules.values()), rows) if not self.excess else set()
        self.cache: dict[Text, tuple[Tree, ...]] = {}

    def interpret(self, text: Text, *, precedence: bool = True, recall: bool = True) -> Answer:
        checked((text, ("?",)))
        if self.contradict:
            return Answer("conflict", ())
        if recall and text in self.facts:
            return Answer("seen", self.facts[text])
        if self.excess:
            return Answer("limit", ())
        s = segment(text, self.atoms, self.longest)
        if s is None:
            return Answer("overlap", ())
        if not s.units:
            return Answer("unknown", ())
        try:
            if not precedence:
                plans = chart(s.frame, tuple(self.rules.values()), set())
            else:
                if len(self.cache) >= 2048:
                    self.cache.clear()
                if s.frame not in self.cache:
                    self.cache[s.frame] = chart(s.frame, tuple(self.rules.values()), self.before)
                plans = self.cache[s.frame]
            if not plans:
                return Answer("unknown", (), (), s.units)
            outcomes = tuple(dict.fromkeys(t.apply(s.units) for t in plans))
            if len(outcomes) > 1:
                return Answer("ambiguous", (), outcomes, s.units, plans)
            return Answer("derived", outcomes[0], outcomes, s.units, plans)
        except Limit:
            return Answer("limit", ())
