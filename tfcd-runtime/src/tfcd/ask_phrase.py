"""Choose an utterance to request before its demonstration is known."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from .constructions import HOLE, Syntax, Text, checked, segment


def questions(
    language: Syntax, pool: Iterable[Text], count: int = 1, *, look: int = 1024
) -> tuple[Text, ...]:
    if type(count) is not int or type(look) is not int or not 1 <= count <= look <= 4096:
        raise ValueError("bad question budget")
    if language.contradict or language.excess:
        return ()
    candidates = list(dict.fromkeys(text for text in pool if text not in language.facts))
    candidates.sort(key=len)
    rows = []
    for text in candidates[:look]:
        checked((text, ("?",)))
        view = segment(text, language.atoms, language.longest)
        if view is None:
            continue
        a = language.interpret(text)
        if a.status == "limit":
            continue
        # Ask for standalone tokens first. Next get missing frames and scope contrasts.
        priority = 0 if len(text) == 1 else 1 if a.status in ("ambiguous", "unknown") else 2
        span = len(text)
        if a.status == "ambiguous":
            # A visible conflict between parses can discriminate on a single answer.
            span = max(2, span - 2)
        rows.append((priority, span, view.frame, view.args, text))
    # Break ties in input order. Do not use the spelling of a token to rank its meaning.
    rows.sort(key=lambda row: row[:2])
    selected = []
    seen: Counter[Text] = Counter()
    asked = set()
    for cap in (2, max(count, 3)):
        for _, _, frame, args, x in rows:
            if x in selected or seen[frame] >= cap or (cap == 2 and (frame, args) in asked):
                continue
            if cap == 2 and frame.count(HOLE) == 2 and args[0] == args[1]:
                continue
            selected.append(x)
            asked.add((frame, args))
            seen[frame] += 1
            if len(selected) == count:
                return tuple(selected)
    return tuple(selected)
