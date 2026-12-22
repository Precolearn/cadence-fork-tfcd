"""Read 25 Hz samples, ask for a name, and anticipate a change in activity."""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from .attention import Match, average
from .ingest import queued_lines
from .journal import Journal, initialize, journal
from .life import Mind
from .motion_stream import MAX_LINE, Collector, calibration, decode
from .movement import Code
from .rhythm import Foresight, pattern
from .scout import coordinates, separation
from .senses import Lesson, Senses, Visit, index


def evidence(examples: tuple[Lesson, ...], m: Match) -> dict[str, Any]:
    def report(k: int | None, d: int | None) -> dict[str, Any] | None:
        if k is None:
            return None
        e = examples[k]
        return dict(lesson=e.tick, second=e.second, word=e.word, distance=d)

    return dict(
        guess=m.guess,
        accepted=m.accepted,
        nearest=report(m.source, m.distance),
        alternative=report(m.opposite, m.rival),
    )


def brief(f: Foresight | None) -> dict[str, Any] | None:
    if f is None:
        return None
    return dict(
        guess=f.guess,
        supported=f.supported,
        suffix=f.path,
        prior_changes=sum(f.votes),
        matches=len(f.matched),
        most_recent=f.matched[-1] if f.matched else None,
        historical_median_seconds=f.seconds,
        net_gain=f.credit,
        baseline=f.committee,
        active=f.branches,
    )


def describe_page(memory: Senses, v: Visit) -> dict[str, Any]:
    return dict(
        question=v.tick,
        session=v.source,
        second=v.second,
        from_ns=v.begin,
        through_ns=v.end,
        prior=evidence(v.prior, v.match()),
        choice=memory.request(v)._asdict(),
        closed=v.closed,
        word=v.word,
    )


def summary(memory: Senses, *, show_id: bool = False) -> dict[str, Any]:
    q = memory.pending
    ask = describe_page(memory, q) if q else None
    if ask and show_id:
        ask["id"] = memory.ticket
    return dict(
        scale=memory.scale,
        session=memory.session,
        through_ns=memory.through,
        seconds=memory.trail.elapsed,
        eligible_seconds=memory.observed,
        spent=memory.spent,
        credit=memory.credit,
        states=memory.trail.total,
        lessons=len(memory.examples),
        words=list(dict.fromkeys(e.word for e in memory.examples)),
        pending=ask,
        physical_authority=False,
    )


def create(owner: Journal, initial: Senses) -> None:
    mind = Mind.recover(owner)
    if mind.senses is not None:
        raise ValueError("an observation memory already exists")
    if initial != Senses(scale=initial.scale, calibration=initial.calibration):
        raise ValueError("expected an empty observer")
    initial.anchors()
    revised = replace(mind, clock=mind.clock + 1, senses=initial)
    owner.publish(revised.clock, revised.pack())


class Observer:
    """A single owner. Observations continue while an unanswered question is retained."""

    def __init__(self, owner: Journal, *, changes: bool = False):
        self.owner = owner
        self.mind = Mind.recover(owner)
        if self.mind.senses is None:
            raise ValueError("initialize the observation memory first")
        self.saved = owner.current
        self.memory = self.mind.senses
        self.changed = False
        self.failed = False
        self.changes = changes
        self.reader = index(self.memory.examples)
        self.anchors = self.memory.anchors()
        self.last_save = self.memory.trail.elapsed
        self.resume = True
        self.previous: Foresight | None = None
        self.collector = Collector()
        self.collector.last = self.memory.through
        self.recent: tuple[Code, ...] = ()
        self.times: tuple[int, ...] = ()
        self.past: tuple[Code, ...] = ()
        self.phase = 0

    def ensure_owner(self) -> None:
        if self.failed or self.owner.current is not self.saved:
            raise RuntimeError("reopen the observation memory")

    def commit(self, memory: Senses) -> None:
        self.ensure_owner()
        updated = replace(self.mind, clock=self.mind.clock + 1, senses=memory)
        self.failed = True
        payload = updated.pack()
        self.saved = self.owner.publish(updated.clock, payload)
        self.last_save = memory.trail.elapsed
        self.mind = updated
        self.memory = memory
        self.failed = False
        self.changed = False

    def announce(self, kind: str) -> dict[str, Any]:
        self.ensure_owner()
        return dict(
            event=kind,
            sha256=self.saved.digest,
            uncommitted_seconds=self.memory.trail.elapsed - self.last_save,
            **summary(self.memory, show_id=True),
        )

    def boundary(self) -> None:
        self.collector.clear()
        self.phase = 0
        self.recent = ()
        self.times = ()
        self.past = ()
        self.previous = None
        self.resume = True

    def segment(self) -> dict[str, Any]:
        self.ensure_owner()
        if self.collector.last < 0 or self.memory.through < 0:
            raise ValueError("the current session has no complete data")
        self.commit(
            replace(
                self.memory,
                session=self.memory.session + 1,
                through=-1,
                trail=self.memory.trail.interrupt(),
            )
        )
        self.boundary()
        self.collector.last = -1
        return self.announce("segment")

    def finish(self) -> dict[str, Any]:
        self.ensure_owner()
        partial = len(self.collector.rows)
        if self.changed:
            self.commit(self.memory)
        self.boundary()
        return dict(**self.announce("saved"), dropped_partial_frames=partial)

    def answer(self, key: str, word: str | None) -> dict[str, Any]:
        self.ensure_owner()
        revised = self.memory.answer(self.mind.clock + 1, key, word)
        learner = index(revised.examples)
        self.commit(revised)
        self.reader = learner
        self.phase = 0
        page = revised.pages[-1]
        return dict(
            **self.announce("learned" if word is not None else "skipped"),
            episode=describe_page(revised, page),
            replay=evidence(revised.examples, self.reader.match(page.code)),
        )

    def forget(self, word: str) -> dict[str, Any]:
        revised = self.memory.forget(word)
        learner = index(revised.examples)
        self.commit(revised)
        self.reader = learner
        self.phase = 0
        return self.announce("forgot")

    def accept(self, data: dict[str, Any]) -> dict[str, Any] | None:
        self.ensure_owner()
        if "reply" in data:
            if set(data) != {"reply", "word"}:
                raise ValueError("expected a question id and a name or null")
            return self.answer(data["reply"], data["word"])
        if data == {"segment": True} and type(data.get("segment")) is bool:
            return self.segment()
        try:
            code, gap = self.collector.append(data)
        except (ValueError, OverflowError, TypeError):
            self.boundary()
            raise
        if gap:
            # Collector retained the new first sample of the next interval.
            fresh = self.collector.rows[:]
            self.boundary()
            self.collector.rows[:] = fresh
            return dict(event="gap", resumed_ns=self.collector.last, physical_authority=False)
        if code is None:
            return None
        return self._observe(code, self.collector.begin, self.collector.last)

    def _observe(self, raw: Code, begin: int, end: int) -> dict[str, Any] | None:
        z = self.anchors.transform(raw) if self.anchors else raw
        self.recent = (*self.recent[-4:], z)
        self.times = (*self.times[-4:], begin)
        code = average(self.recent)
        vote = self.reader.match(code)
        mask = pattern(z, relative=self.anchors is not None)
        prior = self.memory.trail
        trail = (prior.interrupt() if self.resume else prior).step(mask)
        self.resume = False
        changed = trail.total != prior.total
        memory = replace(self.memory, trail=trail, through=end)
        query = False
        if not memory.pending:
            self.phase += 1
            if self.phase == 5:
                drift = separation(coordinates(code), coordinates(self.past[0]))
                memory = memory.consider(
                    tick=self.mind.clock + 1,
                    begin=self.times[0],
                    drift=drift,
                    code=code,
                    match=vote,
                    token=secrets.token_hex(16),
                )
                query = memory.pending is not None
                self.phase = 0
        self.past = (*self.past[-1:], code)
        self.memory = memory
        self.changed = True
        checkpoint = query or trail.elapsed - self.last_save >= 60
        if checkpoint:
            self.commit(memory)
        if self.changes and not (changed or query or checkpoint):
            return None
        out: dict[str, Any] = dict(
            event="state" if changed else "observation",
            second=trail.elapsed,
            session=memory.session,
            at_ns=end,
            state=trail.now,
            observed=mask,
            seconds_in_view=len(self.recent),
            **evidence(memory.examples, vote),
            physical_authority=False,
            sha256=self.saved.digest,
            saved_through_second=self.last_save,
        )
        if changed:
            event = trail.events[-1]
            if not event.start and self.previous is not None:
                out["outcome"] = dict(
                    predicted=self.previous.guess,
                    actual=mask,
                    wait=event.second - trail.events[-2].second,
                )
            self.previous = trail.forecast()
            out["next_change"] = brief(self.previous)
        if query:
            out["question"] = summary(memory, show_id=True)["pending"]
        return out


def emit(message: dict[str, Any]) -> None:
    print(json.dumps(message, ensure_ascii=False, allow_nan=False), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--store", type=Path, required=True, help="a lab directory, locked while reading input"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--new",
        choices=["raw", "public"],
        help="start without names, in raw units or relative to the public reference",
    )
    mode.add_argument(
        "--calibrate", type=Path, help="measure a personal scale from a tfcd-scout reference file"
    )
    mode.add_argument("--forget", help="remove a word and clear the eight saved question pages")
    mode.add_argument(
        "--status", action="store_true", help="show the persisted state without accepting samples"
    )
    parser.add_argument("--queued", action="store_true", help="bounded input for a live producer")
    parser.add_argument(
        "--changes",
        action="store_true",
        help="only output state changes, questions, commits and diagnostics",
    )
    args = parser.parse_args()
    try:
        original = None
        if args.calibrate:
            with args.calibrate.open("rb") as f:
                teacher = calibration(iter(lambda: f.readline(MAX_LINE + 1), b""))
            if not teacher.landmarks:
                raise ValueError("calibration did not yield a reference")
            original = Senses(scale="personal", calibration=teacher.landmarks.points)
        elif args.new:
            original = Senses(scale=args.new)
        if original and not args.store.exists():
            args.store.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            initialize(args.store)
        with journal(args.store) as owner:
            if original:
                create(owner, original)
            live = Observer(owner, changes=args.changes)
            if args.forget is not None:
                emit(live.forget(args.forget))
                return 0
            if args.status:
                emit(live.announce("status"))
                return 0
            emit(live.announce("ready"))

            def handle(row: bytes) -> None:
                if len(row) > MAX_LINE:
                    raise ValueError("oversized frame")
                try:
                    packet = decode(row)
                except (ValueError, RecursionError):
                    live.boundary()
                    emit(
                        dict(
                            event="invalid",
                            reason="one JSON object per line required",
                            physical_authority=False,
                        )
                    )
                    return
                try:
                    result = live.accept(packet)
                except (ValueError, OverflowError, TypeError) as ex:
                    if live.failed:
                        raise
                    emit(dict(event="invalid", reason=str(ex)[:120], physical_authority=False))
                    return
                if result:
                    emit(result)

            if args.queued:
                queued_lines(sys.stdin.fileno(), MAX_LINE, handle)
            else:
                while line := sys.stdin.buffer.readline(MAX_LINE + 1):
                    handle(line)
            emit(live.finish())
    except (OSError, ValueError, RuntimeError, OverflowError, ArithmeticError, RecursionError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
