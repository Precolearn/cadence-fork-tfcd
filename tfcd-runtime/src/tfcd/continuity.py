"""Host-only durability for one quiescent S1/S2 timeline and independent intervention budget."""

from __future__ import annotations

from dataclasses import replace

from .certificates import Array
from .intervention import Interventions, Request, Tier
from .journal import Journal, Record
from .session import AuditSession, Choice


class Motor:
    """The sensor owner must replay only unacknowledged inputs after a restart."""

    def __init__(self, owner: Journal, model: Array):
        self.owner = owner
        row = owner.current
        self.session = (
            AuditSession.restore(model, row.data) if row.data else AuditSession(model, guarded=True)
        )
        if self.session.next_tick != row.tick:
            raise ValueError("journal/checkpoint clock mismatch")
        self.peak_pending = 0

    def step(self, tick: int, reading: Array, reward: bool | None, *, replay: int = 0) -> Choice:
        if type(tick) is not int or tick != self.session.next_tick:
            raise ValueError("duplicate or missing observation")
        t = 1 + tick * 1_000_000
        c = self.session.observe(reading, reward, release_ns=t, entered_ns=t, stamp_ns=t + 10)
        if c.detached:
            raise RuntimeError("event loss")
        # One producer, one synchronous consumer. An S2 event exists from tick 1.
        self.peak_pending = max(self.peak_pending, self.session.pending)
        row = self.session.update(replay=replay)
        if (row is None) != (tick == 0) or self.session.pending:
            raise RuntimeError("not a complete transition")
        return c

    def commit(self) -> Record:
        return self.owner.publish(self.session.next_tick, self.session.checkpoint())


class PaidWindow:
    """Host adapter. Instantiate once per freshly committed, disjoint reservation."""

    def __init__(self, base: int, ceiling: int, *, seed: int = 200, null_windows: bool = False):
        if not 0 <= base < ceiling <= 2**32:
            raise ValueError("invalid reservation")
        self.base, self.ceiling = base, ceiling
        self.gate = Interventions(seed, spent=self.base, null_windows=null_windows)
        self.last = self.base
        self.used = 0
        self.suppressed = 0

    def observe(self, x: Array) -> Request:
        if self.used >= self.ceiling - self.base:
            raise ValueError("depleted batch")
        r = self.gate.observe(x)
        if not self.last <= r.authorized_pair_count <= min(self.last + 1, self.ceiling):
            raise RuntimeError("invalid intervention ordinal")
        self.last = r.authorized_pair_count
        self.used += 1
        if self.base and self.used <= 95 and r.tier == Tier.MICRO:
            self.suppressed += 1
            return replace(r, tier=Tier.CALM)
        return r


class Reserved(PaidWindow):
    """New session after a durable reservation. Burn unused ordinals on restart."""

    def __init__(self, owner: Journal, frames: int, *, seed: int = 200, null_windows: bool = False):
        super().__init__(*owner.reserve(frames), seed=seed, null_windows=null_windows)
