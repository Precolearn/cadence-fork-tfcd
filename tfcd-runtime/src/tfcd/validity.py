"""Bounded, offline comparisons for two binary votes. No actor or hardware access."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

LIMIT = 4
HISTORY = 8
Reason = Literal[
    "unavailable", "both_suspect", "candidate_suspect", "local_suspect", "advantage", "local"
]


@dataclass(slots=True)
class _Risk:
    level: int = 0
    suspect: bool = False

    def record(self, wrong: bool) -> None:
        self.level = min(LIMIT, max(0, self.level + (1 if wrong else -1)))
        if self.level in (0, LIMIT):
            self.suspect = self.level == LIMIT


@dataclass(frozen=True, slots=True)
class Assessment:
    """State before the action. A local fallback can itself need independent review."""

    tick: int
    candidate: int | None
    local: int
    candidate_risk: int
    local_risk: int
    candidate_suspect: bool
    local_suspect: bool
    margin: int

    @property
    def use_candidate(self) -> bool:
        return (
            self.candidate is not None
            and not self.candidate_suspect
            and self.margin >= (1 if self.local_suspect else 2)
        )

    @property
    def action(self) -> int:
        return self.candidate if self.candidate is not None and self.use_candidate else self.local

    @property
    def needs_review(self) -> bool:
        return self.local_suspect and not self.use_candidate

    @property
    def reason(self) -> Reason:
        if self.candidate is None:
            return "unavailable"
        if self.candidate_suspect:
            return "both_suspect" if self.local_suspect else "candidate_suspect"
        if self.local_suspect:
            return "local_suspect"
        return "advantage" if self.use_candidate else "local"


def _bit(value: int) -> bool:
    return type(value) is int and value in (0, 1)


class ValidityGate:
    """One instance per stream and source pair. Set candidate=None for a mandatory local decision.

    Feedback must describe this exact binary choice, with one correct action and
    action-independent observations. The alternative's score is inferred, never observed.
    """

    def __init__(self) -> None:
        self._candidate = _Risk()
        self._local = _Risk()
        self._gains: deque[int] = deque(maxlen=HISTORY)
        self._pending: Assessment | None = None
        self._tick = 0

    def choose(self, tick: int, *, candidate: int | None, local: int) -> Assessment:
        if self._pending is not None:
            raise RuntimeError("settle the preceding decision first")
        if type(tick) is not int or tick != self._tick or tick >= 2**64:
            raise ValueError("expected the next sequential tick")
        if not _bit(local) or (candidate is not None and not _bit(candidate)):
            raise ValueError("expected binary votes")
        self._pending = Assessment(
            tick,
            candidate,
            local,
            self._candidate.level,
            self._local.level,
            self._candidate.suspect,
            self._local.suspect,
            sum(self._gains) if candidate is not None else 0,
        )
        return self._pending

    def settle(self, decision: Assessment, *, success: bool | None) -> None:
        """Consume the original decision once. None breaks the comparison history."""
        if self._pending is None or decision is not self._pending:
            raise ValueError("unmatched decision")
        if success is not None and type(success) is not bool:
            raise ValueError("expected a boolean or missing outcome")
        if success is None or decision.candidate is None:
            self._gains.clear()
        if success is not None:
            reported = decision.action ^ int(not success)
            local_wrong = decision.local != reported
            self._local.record(local_wrong)
            if decision.candidate is not None:
                candidate_wrong = decision.candidate != reported
                self._candidate.record(candidate_wrong)
                self._gains.append(int(local_wrong) - int(candidate_wrong))
        self._pending = None
        self._tick += 1


class ReportMonitor:
    """Compare same-action outcomes after each choice. A conflict cannot identify the liar."""

    def __init__(self) -> None:
        self._remaining = 0
        self._tick = 0

    @property
    def suspect(self) -> bool:
        return self._remaining > 0

    def observe(self, tick: int, *, success: bool, check: bool | None) -> None:
        if type(tick) is not int or tick != self._tick or tick >= 2**64:
            raise ValueError("expected the next sequential tick")
        if type(success) is not bool or (check is not None and type(check) is not bool):
            raise ValueError("expected matched boolean outcomes")
        if check is not None:
            self._remaining = 2 if check != success else max(0, self._remaining - 1)
        self._tick += 1
