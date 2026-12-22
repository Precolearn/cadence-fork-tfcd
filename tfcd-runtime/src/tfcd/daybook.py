"""Single-writer lab transactions for an agent reflecting on past motion."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .attention import Match
from .diary import LAST, Diary, Page, reading
from .landmarks import RATIO
from .motion_book import Example, MotionBook
from .motion_data import DURATIONS
from .outlook import public as forecast_public
from .recipes import integer
from .reminisce import basis, describe, explain, find, location, question, status, verdict

if TYPE_CHECKING:
    from .lab import Lab


def publish(lab: Lab, day: Diary, book: MotionBook) -> None:
    current = lab.mind.clock
    if current != lab.owner.current.tick or lab.revoked:
        raise RuntimeError("reopen the lab")
    revised = replace(lab.mind, clock=current + 1, diary=day, motion=book if book.examples else None)
    body = revised.pack()
    lab.revoked = True
    lab.dialogue.previous = None
    lab.diary_focus = None
    lab.token = None
    lab.owner.publish(revised.clock, body)
    lab.mind = revised
    lab.revoked = False


def heard(
    day: Diary, book: MotionBook, tick: int, op: str, word: str | None = None
) -> tuple[Diary, MotionBook]:
    if op == "again":
        return day.again(), book
    if op in ("public", "passed", "custom"):
        return day.reply(book, tick, op, word)
    if op not in ("study", "pause"):
        raise ValueError("invalid diary activity")
    day = day.advance(tick, book)
    if day.pending and op == "study":
        return day.reply(book, tick, "public")
    return day, book


def lesson(example: Example) -> dict[str, Any]:
    return dict(
        tick=example.tick,
        person=example.person,
        stop=example.second + 1,
        word=example.word,
        public=example.teacher,
    )


def informed(records: tuple[Example, ...], match: Match) -> dict[str, Any]:
    return dict(
        guess=match.guess,
        accepted=match.accepted,
        distance=match.distance,
        rival=match.rival,
        source=lesson(records[match.source]) if match.source is not None else None,
        alternative=lesson(records[match.opposite]) if match.opposite is not None else None,
        text=describe(match),
        evidence=basis(records, match),
        size=len(records),
    )


def header(page: Page) -> dict[str, Any]:
    return dict(
        tick=page.tick,
        cycle=page.at.cycle,
        person=page.at.person,
        stop=page.at.stop,
        word=page.word,
        result=page.result,
    )


def details(page: Page, book: MotionBook) -> dict[str, Any]:
    prior = page.prior
    after = page.replay().examples
    now = book.examples
    same = next((e for e in now if (e.person, e.second + 1) == (page.at.person, page.at.stop)), None)
    original = verdict(page, prior)
    updated = verdict(page, after)
    earlier = informed(prior, original)
    if original.source is not None:
        nearest = prior[original.source]
        subset = prior[: original.source] + prior[original.source + 1 :]
        without = informed(subset, verdict(page, subset))
        without["removed"] = lesson(nearest)
    else:
        without = None
    return dict(
        **header(page),
        at=location(page),
        observed=earlier,
        reason=explain(page),
        question=page.evidence()._asdict(),
        after=informed(after, updated),
        now=informed(now, verdict(page, now)),
        response=status(page),
        replay=bool(same),
        without=without,
        completed=page.completed,
        revision=bool(
            page.word and original.guess and original.guess != page.word and updated.accepted == page.word
        ),
    )


def view(lab: Lab, selected: int | None = None, answer: str | None = None) -> dict[str, Any]:
    day = lab.mind.diary or Diary()
    c = day.cursor
    book = lab.mind.motion or MotionBook()
    p = find(day, selected) if c.stop or selected is not None else None
    if selected is not None and p is None:
        raise ValueError("that record is no longer present")
    if p:
        subject, end = p.at.person, p.at.stop
    else:
        subject, end = c.person, c.stop
    preview = end == 0 and p is None
    if preview:
        end = 60
    points = [
        [round(v / RATIO, 4) for v in reading(subject, i)[::10]] for i in range(max(0, end - 60), end)
    ]
    event = details(p, book) if p else None
    age = sum(DURATIONS[: c.person - 1]) + c.stop
    return dict(
        cycle=c.cycle,
        person=c.person,
        stop=c.stop,
        length=c.length,
        spent=c.spent,
        credit=c.stop // 60 - c.spent,
        elapsed=age,
        total=sum(DURATIONS),
        pending=day.pages[-1].tick if day.pending else None,
        finished=c.finished,
        series=points,
        preview=preview,
        plot_person=subject,
        plot_stop=end,
        outlook=forecast_public(subject, 0 if preview else end),
        new_question=bool(p and p.tick == lab.mind.clock),
        entry=event,
        history=[header(r) for r in reversed(day.pages)],
        lessons=len(book.examples),
        words=dict(Counter(r.word for r in book.examples)),
        answer=answer,
        sha256=lab.owner.current.digest,
        physical_authority=False,
    )


def reply(lab: Lab, q: str) -> dict[str, Any]:
    stamp = lab.owner.current.digest
    ref = lab.diary_focus
    select = ref[1] if ref and ref[0] == stamp else None
    text, p = question(
        lab.mind.diary or Diary(), lab.mind.motion or MotionBook(), lab.mind.workshop, q, select
    )
    lab.diary_focus = (stamp, p.tick) if p else None
    return dict(
        kind="diary",
        text=text,
        source="公開動作日誌",
        path=[],
        keys=[],
        physical_authority=False,
        tick=p.tick if p else None,
        sha256=stamp,
    )


def exchange(lab: Lab, r: dict[str, Any]) -> dict[str, Any]:
    op = r["op"]
    base = {"action", "op"}
    if op == "open" and set(r) == base:
        return view(lab)
    base.add("sha256")
    if r["sha256"] != lab.owner.current.digest:
        raise ValueError("stale observation")
    book = lab.mind.motion or MotionBook()
    day = lab.mind.diary or Diary()
    if op in ("read", "say"):
        expected = base | {"tick"} if op == "read" else base | {"tick", "text"}
        if set(r) != expected:
            raise ValueError("only a short question or a known observation is allowed")
        tick = None if r["tick"] is None else integer(r["tick"], LAST)
        if op == "read":
            return view(lab, tick)
        response, row = question(day, book, lab.mind.workshop, r["text"], tick)
        return view(lab, row.tick if row else None, response)
    if op in ("public", "passed", "custom"):
        base.add("tick")
        if not day.pending or integer(r["tick"], LAST) != day.pages[-1].tick:
            raise ValueError("answering a different question")
    if op == "custom":
        base.add("word")
    if set(r) != base:
        raise ValueError("unknown diary fields")
    next_day, next_book = heard(day, book, lab.mind.clock + 1, op, r.get("word"))
    publish(lab, next_day, next_book)
    return view(lab)
