"""One ordered input lane. The producer never owns a partially taught model."""

from __future__ import annotations

import os
import select
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Condition, Thread

CAPACITY = 4
MAX_WAIT_NS = 1_000_000_000


def raw() -> int:
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


@dataclass(frozen=True, slots=True)
class Packet:
    index: int
    ready: int
    payload: bytes


class Ingress:
    """One producer, up to four pending byte strings plus the item being handled.

    Clean EOF drains every accepted item. On failure the current item may commit,
    pending input is abandoned, and the session must be reopened to read the journal.
    """

    def __init__(self, consume: Callable[[Packet], None], *, limit: int = 4096):
        if type(limit) is not int or not 0 < limit <= 4096:
            raise ValueError("invalid input limit")
        self.limit = limit
        self.consume = consume
        self.items: deque[Packet] = deque()
        self.gate = Condition()
        self.peak = self.accepted = self.completed = self.max_wait_ns = 0
        self.closing = False
        self.cancelled = False
        self.error: BaseException | None = None
        self.worker = Thread(name="tfcd-input", target=self._run)

    def check(self) -> None:
        with self.gate:
            if self.error is not None:
                raise RuntimeError(f"input handling failed: {self.error}") from self.error
            if self.cancelled or self.closing or not self.worker.is_alive():
                raise RuntimeError("inactive input lane")

    def post(self, payload: bytes) -> Packet:
        with self.gate:
            self.check()
            if type(payload) is not bytes or not 0 < len(payload) <= self.limit:
                self.cancelled = True
                self.gate.notify_all()
                raise ValueError("expected a bounded immutable input")
            if len(self.items) >= CAPACITY:
                self.cancelled = True
                self.gate.notify_all()
                raise RuntimeError("input queue full")
            item = Packet(self.accepted, raw(), payload)
            self.items.append(item)
            self.accepted += 1
            self.peak = max(self.peak, len(self.items))
            self.gate.notify()
            return item

    def _run(self) -> None:
        try:
            while True:
                with self.gate:
                    self.gate.wait_for(lambda: self.cancelled or self.closing or bool(self.items))
                    if self.cancelled or not self.items:
                        return
                    item = self.items.popleft()
                wait = raw() - item.ready
                if wait > MAX_WAIT_NS or wait < 0:
                    raise RuntimeError("stale queued input")
                if item.index != self.completed:
                    raise RuntimeError("out-of-order input")
                self.max_wait_ns = max(wait, self.max_wait_ns)
                self.consume(item)
                self.completed += 1
        except BaseException as exc:
            with self.gate:
                self.error = exc
                self.cancelled = True
                self.gate.notify_all()

    @contextmanager
    def running(self) -> Iterator[Ingress]:
        self.worker.start()
        try:
            yield self
        except BaseException:
            with self.gate:
                self.cancelled = True
            raise
        finally:
            with self.gate:
                self.closing = True
                self.gate.notify_all()
            self.worker.join()
            self.items.clear()
        if self.error is not None:
            raise RuntimeError(f"input handling failed: {self.error}") from self.error
        if self.cancelled or self.accepted != self.completed:
            raise RuntimeError("input delivery incomplete")


def queued_lines(fd: int, limit: int, handle: Callable[[bytes], None]) -> None:
    """Read complete lines. Check worker health even with an idle or partial input pipe."""
    with Ingress(lambda packet: handle(packet.payload), limit=limit).running() as lane:
        pending = b""
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        while True:
            lane.check()
            if not poller.poll(200):
                continue
            block = os.read(fd, limit)
            if not block:
                if pending:
                    lane.post(pending)
                return
            rows = (pending + block).split(b"\n")
            pending = rows.pop()
            for line in rows:
                lane.post(line + b"\n")
            if len(pending) > limit:
                raise ValueError("overlong queued input")
