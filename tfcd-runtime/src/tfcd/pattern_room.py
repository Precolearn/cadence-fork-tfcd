"""One schema for the observation, naming and simulator page."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .induction import point
from .pattern_action import COURSES, advance, learn, matchable, publish, teach, try_goal
from .pattern_book import LIMIT, WORDS, Concept, Goal, PatternBook, Trial
from .pattern_samples import Scene, pool, recent
from .pattern_words import answer, describe, summary
from .patterns import catalogue
from .rhythm import site_name
from .worlds import NAMES, SIZE

if TYPE_CHECKING:
    from .lab import Lab


def scene(x: Scene) -> dict[str, Any]:
    return dict(
        key=x.key,
        person=x.person,
        seconds=x.stamps,
        masks=x.masks,
        titles=[site_name(y) if y else "皆未達門檻" for y in x.masks],
    )


def recorded(t: Trial, book: PatternBook) -> dict[str, Any]:
    earlier = book.intent(t.goal, t.start)
    return dict(
        tick=t.tick,
        world=t.world,
        place=NAMES[t.world],
        goal=t.goal.phrase(),
        key=t.key,
        keys=t.keys,
        expected=t.expected,
        seen=t.seen,
        ok=t.success,
        new=t.key not in earlier.taught,
        text=describe(t),
        source=t.source,
    )


def report(v: Concept) -> dict[str, Any]:
    review = v.review()
    m = review.exact
    q = v.ask()
    return dict(
        word=v.word,
        examples=len(v.labels),
        possible=m.count,
        reviewed=review.near.count,
        ready=v.mixed() and bool(m.count),
        resolved=v.mixed() and m.count == 1 and review.near.count == 1,
        machine=v.word in COURSES and matchable(v, COURSES[v.word]),
        next=q.key if q else None,
    )


def view(
    lab: Lab, word: str, *, event: dict[str, Any] | None = None, response: str | None = None
) -> dict[str, Any]:
    mind = lab.mind
    book = mind.patterns
    v = book.get(word)
    question = v.ask()
    review = v.review()
    meanings = review.near
    cards = pool()
    archived = book.totals()
    taken = [v.word for v in book.words]
    signal = recent(mind.senses.trail) if mind.senses else ()
    mistakes = set(v.conflicts())
    alternatives = set(v.alternatives())
    rules = [r.description for r in meanings.examples()]
    latest = event["key"] if event and event["kind"] in ("example", "revise", "label") else None
    return dict(
        sha256=lab.owner.current.digest,
        clock=mind.clock,
        physical_authority=False,
        focus=report(v),
        words=[report(item) for item in book.words],
        open_words=[w for w in COURSES if w not in taken] if len(taken) < WORDS else [],
        max_words=WORDS,
        max_examples=LIMIT,
        all_rules=len(catalogue()),
        summary=summary(v),
        candidates=rules,
        question=dict(
            **scene(cards[question.key]),
            yes=question.yes,
            no=question.no,
            checking=review.checking(question),
        )
        if question
        else None,
        examples=[
            dict(
                **scene(cards[item.key]),
                tick=item.tick,
                answer=item.yes,
                teacher=item.teacher,
                conflict=item.key in mistakes,
                restore=item.key in alternatives,
            )
            for item in v.labels
        ],
        lessons=sum(len(c.labels) for c in book.words),
        resolved=sum(
            c.mixed() and c.theory().count == 1 and c.review().near.count == 1 for c in book.words
        ),
        attempts=sum(p.attempts for p in archived.values()),
        completed=sum(p.attempts - p.missed for p in archived.values()),
        worlds=[
            dict(
                key=k,
                name=n,
                live=mind.ready(k),
                trials=sum(p.attempts for p in archived.values() if p.world == k),
            )
            for k, n in NAMES.items()
        ],
        recent=[recorded(t, book) for t in reversed(book.trials)],
        personal=[
            dict(**scene(s), matches=meanings.read(s.key) if v.mixed() and review.exact.count else None)
            for s in signal
        ],
        card=scene(cards[latest]) if latest else None,
        event=event,
        answer=response,
    )


def exchange(lab: Lab, r: dict[str, Any]) -> dict[str, Any]:
    op = r["op"]
    exactly = set(r)
    common = {"action", "op"}
    book = lab.mind.patterns
    if op == "open" and exactly == common:
        return view(lab, book.words[-1].word if book.words else next(iter(COURSES)))
    common.add("sha256")
    if r["sha256"] != lab.owner.current.digest or lab.mind.clock != lab.owner.current.tick:
        raise ValueError("another trial is active")
    if op == "advance" and exactly == common:
        event = advance(lab)
        return view(lab, event["word"], event=event)
    common.add("word")
    v = book.get(r["word"])
    word = v.word
    if op == "read" and exactly == common:
        return view(lab, word)
    if op == "say" and exactly == common | {"text"}:
        return view(lab, word, response=answer(lab, word, r["text"]))
    if op in ("label", "revise") and exactly == common | {"key", "answer"}:
        if not isinstance(r["key"], str) or (op == "revise") != any(x.key == r["key"] for x in v.labels):
            raise ValueError("unknown example")
        event = learn(lab, word, r["key"], r["answer"])
    elif op == "example" and exactly == common and word in COURSES:
        event = teach(lab, word, COURSES[word])
    elif op == "forget" and exactly == common | {"confirmation"} and r["confirmation"] == word:
        publish(lab, book.forget(word))
        event = dict(kind="forgot", word=word)
    elif op == "travel" and exactly == common | {"second", "negate", "world", "copy", "avoid"}:
        goal = Goal(word, r["second"], r["negate"])
        avoid = point(r["avoid"], SIZE) if r["avoid"] is not None else None
        event = try_goal(lab, goal, r["world"], copy=r["copy"], avoid=avoid)
    else:
        raise ValueError("unknown order request")
    return view(lab, word, event=event)
