"""Optional single-owner audit of consecutive native decisions, outside the timed actor."""

from __future__ import annotations

import struct
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from .certificates import Array
from .session import AuditSession, Choice

Incomplete = Literal["undelivered", "not_executed", "unobserved"]
Outcome = Literal["success", "failure", "undelivered", "not_executed", "unobserved"]


@dataclass(frozen=True, slots=True)
class CrossCheck:
    """Host-supplied second report. Identity and independence require external evidence."""

    stream: str
    tick: int
    source: str
    checked_ns: int
    success: bool


@dataclass(frozen=True, slots=True)
class FeedbackEvent:
    stream: str
    tick: int
    reading: tuple[float, ...]
    observed_ns: int
    stamp_ns: int
    model_version: int
    model_source_ns: int | None
    proposed: int
    local: int
    issued: int
    used_local: bool
    context_before: int
    feedback_source: str
    outcome: Outcome = "unobserved"
    context_after: int | None = None
    received_ns: int | None = None
    written: bool | None = None
    published_version: int | None = None
    replay_steps: int = 0
    published_ns: int | None = None
    model_published_ns: int | None = None
    check: CrossCheck | None = None


@dataclass(frozen=True, slots=True)
class Step:
    choice: Choice
    update: bytes | None
    event: FeedbackEvent | None  # Always belongs to the preceding choice.


class TracedSession:
    """One observation followed by one S2 update. Emit records, retain only the pending action.

    Use a fresh ID per stream. Host times share one clock. Missing timestamps stay unknown.
    An opt-in second source may report on the pending action. It never trains the actor.
    """

    def __init__(
        self,
        stream: str,
        packed: Array,
        *,
        guarded: bool = False,
        tau_ns: int = 8_000_000,
        feedback_source: str = "feedback",
        verifier: str | None = None,
    ):
        if not isinstance(stream, str) or not stream.strip():
            raise ValueError("a stream identifier is required")
        if not isinstance(feedback_source, str) or not feedback_source.strip():
            raise ValueError("missing feedback source")
        if verifier is not None and (
            not isinstance(verifier, str)
            or not verifier.strip()
            or verifier.strip().casefold() == feedback_source.strip().casefold()
        ):
            raise ValueError("a distinct verifier is required")
        self._stream = stream
        self._feedback_source = feedback_source
        self._verifier = verifier
        self._checks = 0
        self._published_ns: int | None = None
        self._last_check_ns: int | None = None
        self._session = AuditSession(packed, guarded=guarded, tau_ns=tau_ns)
        self._pending: FeedbackEvent | None = None
        self._closed = False
        self._sources = self._writes = self._replays = self._publications = 0

    @property
    def sources(self) -> int:
        return self._sources

    @property
    def writes(self) -> int:
        return self._writes

    @property
    def replays(self) -> int:
        return self._replays

    @property
    def training_steps(self) -> int:
        return self._writes + self._replays

    @property
    def independent_checks(self) -> int:
        """Matched second-source reports, not a claim that the named source is trustworthy."""
        return self._checks

    @property
    def last_check_ns(self) -> int | None:
        return self._last_check_ns

    def checkpoint(self) -> bytes:
        """Native state only. The caller owns the emitted audit trail."""
        return self._session.checkpoint()

    def close(self, reason: Incomplete = "unobserved") -> FeedbackEvent:
        """Record a terminal action without injecting a synthetic reward into S1 or S2."""
        if self._closed or self._pending is None:
            raise RuntimeError("no pending decision")
        if reason not in ("undelivered", "not_executed", "unobserved"):
            raise ValueError("only an incomplete outcome can end a stream")
        self._closed = True
        return replace(self._pending, outcome=reason)

    def step(
        self,
        reading: Array,
        last_reward: bool | None,
        *,
        release_ns: int,
        entered_ns: int,
        stamp_ns: int,
        replay: int = 0,
        publish: bool = True,
        publication_ns: int | None = None,
        check: CrossCheck | None = None,
    ) -> Step:
        if self._closed:
            raise RuntimeError("closed trace")
        if type(replay) is not int or not 0 <= replay <= 256 or type(publish) is not bool:
            raise ValueError("invalid work budget")
        previous = self._pending
        if self._published_ns is not None and entered_ns < self._published_ns:
            raise ValueError("observation cannot consume a future publication")
        if publication_ns is not None and (
            previous is None
            or not publish
            or type(publication_ns) is not int
            or not stamp_ns <= publication_ns < 2**64
        ):
            raise ValueError("publication requires a submitted update after seal")
        if check is not None and (
            previous is None
            or self._verifier is None
            or not isinstance(check, CrossCheck)
            or check.source != self._verifier
            or check.stream != previous.stream
            or type(check.tick) is not int
            or check.tick != previous.tick
            or type(check.success) is not bool
            or type(check.checked_ns) is not int
            or not previous.stamp_ns <= check.checked_ns <= entered_ns
        ):
            raise ValueError("unmatched independent report")
        x = np.ascontiguousarray(reading, dtype="<f8")
        choice = self._session.observe(
            x, last_reward, release_ns=release_ns, entered_ns=entered_ns, stamp_ns=stamp_ns
        )
        self._closed = True  # Never resume a partially accounted native step.
        update = self._session.update(replay=replay, publish=publish)
        model_published_ns = self._published_ns
        if choice.version != self._publications:
            raise RuntimeError("unexpected snapshot version")
        event = None
        if previous is None:
            if update is not None or choice.tick != 0:
                raise RuntimeError("unexpected initial feedback")
        else:
            if update is None or last_reward is None:
                raise RuntimeError("missing source event")
            source, version, observed, _, trained, changed = struct.unpack_from("<6Q", update)
            if (
                source != previous.tick
                or source + 1 != choice.tick
                or observed != previous.observed_ns
                or version != self._publications + 1
                or changed > int(last_reward)
                or trained != self.training_steps + changed
            ):
                raise RuntimeError("native feedback and audit trail disagree")
            self._sources += 1
            self._writes += changed
            if publish:
                self._publications += 1
                self._published_ns = publication_ns
            if check is not None:
                self._checks += 1
                self._last_check_ns = check.checked_ns
            # The single-model replay buffer never empties after its first accepted positive.
            # Update.trained precedes this call's rehearsal. The next Update checks the total.
            rehearsed = replay if self._writes else 0
            self._replays += rehearsed
            event = replace(
                previous,
                outcome="success" if last_reward else "failure",
                context_after=choice.context,
                received_ns=entered_ns,
                written=bool(changed),
                published_version=version if publish else None,
                replay_steps=rehearsed,
                published_ns=publication_ns,
                check=check,
            )
        proposed, local = struct.unpack_from("<QQ", choice.raw, 9 * 8)
        self._pending = FeedbackEvent(
            self._stream,
            choice.tick,
            tuple(float(v) for v in x),
            release_ns,
            choice.stamp_ns,
            choice.version,
            choice.source_ns,
            proposed,
            local,
            choice.action,
            choice.local,
            choice.context,
            self._feedback_source,
            model_published_ns=model_published_ns,
        )
        self._closed = False
        return Step(choice, update, event)
