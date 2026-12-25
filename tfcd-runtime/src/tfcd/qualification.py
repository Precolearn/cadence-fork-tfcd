"""Research-only evidence of prior applicability, separate from a current performance alarm."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .validity import Assessment, ValidityGate

Status = Literal["unproven", "supported", "expired"]


@dataclass(slots=True)
class _Evidence:
    reports: int = 0
    active: float = 0.0
    established: bool = False

    def record(self, correct: bool) -> None:
        if self.established:
            return
        self.reports += 1
        n = self.reports
        # One new possible starting point per report. Unspent mass is 1 / (n + 1).
        self.active = (self.active + 1 / (n * (n + 1))) * (1.75 if correct else 0.25)
        self.established = self.active + 1 / (n + 1) >= 64

    def status(self, alarm: bool) -> Status:
        if not self.established:
            return "unproven"
        return "expired" if alarm else "supported"


@dataclass(frozen=True, slots=True)
class QualifiedChoice:
    comparison: Assessment
    candidate_status: Status
    local_status: Status

    @property
    def use_candidate(self) -> bool:
        return (
            self.comparison.candidate is not None
            and self.candidate_status == "supported"
            and (self.comparison.margin > 0 or self.local_status == "expired")
        )

    @property
    def action(self) -> int:
        c = self.comparison.candidate
        return c if c is not None and self.use_candidate else self.comparison.local

    @property
    def needs_review(self) -> bool:
        return not self.use_candidate and self.local_status != "supported"


class QualifiedGate:
    """One binary source pair per stream. Never infer validity from the current outcome."""

    def __init__(self) -> None:
        self._pair = ValidityGate()
        self._candidate = _Evidence()
        self._local = _Evidence()
        self._pending: QualifiedChoice | None = None

    @property
    def established(self) -> tuple[bool, bool]:
        """Ever crossed the evidence threshold, including after the last settlement."""
        return self._candidate.established, self._local.established

    def choose(self, tick: int, *, candidate: int | None, local: int) -> QualifiedChoice:
        pair = self._pair.choose(tick, candidate=candidate, local=local)
        self._pending = QualifiedChoice(
            pair,
            self._candidate.status(pair.candidate_suspect),
            self._local.status(pair.local_suspect),
        )
        return self._pending

    def settle(self, decision: QualifiedChoice, *, success: bool | None) -> None:
        if self._pending is None or decision is not self._pending:
            raise ValueError("unmatched decision")
        if success is not None and type(success) is not bool:
            raise ValueError("expected a boolean or missing outcome")
        pair = decision.comparison
        if success is None:
            self._pair.settle(pair, success=None)
        else:
            reported = decision.action ^ int(not success)
            # The comparison can prefer a different action. Attribute feedback to its own vote.
            self._pair.settle(pair, success=pair.action == reported)
            self._local.record(pair.local == reported)
            if pair.candidate is not None:
                self._candidate.record(pair.candidate == reported)
        self._pending = None
