"""Transport structure, never a button number. Keep competing alignments until distinguished."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations

from .recipes import ACCEPT, ALL, IDS, INDEXES, RULES, SLOTS, Notebook, Question, certain, members

Chart = tuple[int, ...]
Mapping = tuple[int, ...]


def rename(mask: int, source_to_target: Mapping) -> int:
    return sum(1 << source_to_target[v] for v in members(mask))


def transport(chart: Chart, mapping: Mapping) -> Chart:
    out = [0] * len(chart)
    for i, definition in enumerate(chart):
        terms = tuple(sorted(rename(q, mapping) for q in RULES[definition]))
        out[mapping[i]] = IDS[terms]
    return tuple(out)


@lru_cache(maxsize=96)
def candidates(source: Chart, left: Mapping, right: Mapping) -> tuple[tuple[Mapping, Chart], ...]:
    unknown = tuple(k for k in SLOTS if k not in left)
    available = tuple(k for k in SLOTS if k not in right)
    rules = []
    for order in permutations(available):
        move = dict(zip(left + unknown, right + order, strict=True))
        target = tuple(move[i] for i in SLOTS)
        rules.append((target, transport(source, target)))
    return tuple(rules)


@lru_cache(maxsize=2048)
def split_mappings(rules: tuple[int, ...], lamp: int) -> tuple[int, int, int]:
    # One vote per remaining alignment. Pre-index all masks for the distinct
    # possible functions of this effect; symmetric relabelings remain visible.
    counts: dict[int, int] = {}
    for rule in rules:
        counts[rule] = counts.get(rule, 0) + 1
    n = len(rules)
    best = (0, 0, 0, 0)
    for mask in INDEXES:
        if (mask >> lamp) & 1:
            continue
        yes = sum(weight for k, weight in counts.items() if (ACCEPT[mask] >> k) & 1)
        separation = min(yes, n - yes)
        if separation > best[0]:
            best = (separation, mask, yes, n - yes)
            if separation == n // 2:
                break
    return best[1:]


@dataclass(frozen=True, slots=True)
class Parallels:
    """Provisional analogies. These are never written into a local candidate set."""

    matches: tuple[tuple[Mapping, Chart], ...] = ()

    @classmethod
    def find(cls, source: Notebook | None, target: Notebook) -> Parallels:
        if not source or not target.calibrated:
            return cls()
        chart = source.chart
        if chart is None:
            return cls()
        options = tuple(target.at(i).choices for i in SLOTS)
        aligned = candidates(chart, source.anchors, target.anchors)
        return cls(
            tuple(
                (mapping, h)
                for mapping, h in aligned
                if all((bits >> rule) & 1 for bits, rule in zip(options, h, strict=True))
            )
        )

    def meanings(self, lamp: int) -> tuple[int, ...]:
        """Possible target lamps for a named source role. Do not collapse automorphisms."""
        return tuple(sorted({p[lamp] for p, _ in self.matches}))

    def support(self, local: Notebook, *, provisional: bool) -> tuple[int, ...]:
        if not local.calibrated:
            raise ValueError("missing observations")
        if not self.matches or not provisional:
            return tuple(local.at(i).choices for i in SLOTS)
        return tuple(sum(1 << r for r in {h[i] for _, h in self.matches}) for i in SLOTS)

    def ask(self, target: Notebook) -> Question | None:
        if len(self.matches) < 2:
            return None
        best = None
        score = (0, 0, 0)
        for p in SLOTS:
            definitions = tuple(sorted(h[p] for _, h in self.matches))
            if definitions[0] == definitions[-1]:
                continue
            mask, yes, no = split_mappings(definitions, p)
            key = target.at(p).key
            rank = (min(yes, no), -mask.bit_count(), -key)
            if score < rank:
                best = Question(key, mask, yes, no, True)
                score = rank
        return best


@lru_cache(maxsize=512)
def witnesses(lamp: int, rule: int) -> tuple[int, ...]:
    """The least positive and greatest negative masks suffice by monotonicity."""
    high = ALL ^ (1 << lamp)
    terms = RULES[rule]
    if terms == (0,):
        return (0,)
    if len(terms) == 2:
        return (*terms, high ^ terms[0] ^ terms[1])
    return (*terms, *(high ^ (1 << j) for j in members(terms[0])))


def contrast(board: Notebook, prior: Parallels) -> Question | None:
    """Confirm an agreed analogy locally. No imported answer is counted as evidence."""
    if not prior.matches:
        return None
    best = None
    highest = 0
    agreement = prior.support(board, provisional=True)
    for p in SLOTS:
        s = board.at(p)
        if s.known is not None:
            continue
        rule = certain(agreement[p])
        if rule is None:
            continue
        for mask in witnesses(p, rule):
            yes = (s.choices & ACCEPT[mask]).bit_count()
            no = s.choices.bit_count() - yes
            # Prefer the test that eliminates the most options if the prior is right.
            removal = no if (ACCEPT[mask] >> rule) & 1 else yes
            if removal > highest:
                highest = removal
                best = Question(s.key, mask, yes, no, True)
    return best


def propose(board: Notebook, prior: Parallels) -> Question | None:
    """Prefer a contrast separating interpretations. Then verify every local rule."""
    if not board.calibrated:
        return board.ask()
    if board.chart:
        return None
    return prior.ask(board) or contrast(board, prior) or board.ask()


def recipe(bits: int, names: tuple[str, ...]) -> str:
    chosen = certain(bits)
    if chosen is None:
        return f"尚有 {bits.bit_count()} 種可能"
    if chosen == 0:
        return "不用其他材料"
    return " 或 ".join("＋".join(names[j] for j in members(q)) for q in RULES[chosen])
