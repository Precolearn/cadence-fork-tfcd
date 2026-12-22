"""A bounded, single-owner worker. It can access only the existing simulated listener."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import Condition, Thread
from typing import Any

from .response import Listener

CAPACITY = 4
MAX_WAIT = 1_000_000_000


class Background:
    """The producer never waits on simulation. Stop on overload, failure or stale observations."""

    def __init__(self, listener: Listener, emit: Callable[[dict[str, Any]], None]):
        if listener.require_all:
            raise ValueError("use the standard three-site listener for consecutive watch readings")
        self.listener = listener
        self.emit = emit
        self.queue: deque[tuple[int, dict[str, Any]]] = deque()
        self.gate = Condition()
        self.peak = 0
        self.accepted = 0
        self.processed = 0
        self.wait_ns = 0
        self.work_ns = 0
        self.stopped = False
        self.closing = False
        self.error: BaseException | None = None
        self.worker = Thread(target=self._run, name="tfcd-simulation")

    def _check(self) -> None:
        if self.error is not None:
            raise RuntimeError("background simulation stopped") from self.error

    def submit(self, event: dict[str, Any]) -> None:
        # Do not send raw samples, reference labels or a mutable site dictionary into the worker.
        data = {"event": event["event"]}
        if data["event"] == "observation":
            for k in ("agreement", "clip", "sha256"):
                data[k] = event[k]
        elif data["event"] != "gap":
            raise ValueError("expected a watch observation or a gap")
        with self.gate:
            self._check()
            if not self.worker.is_alive() or self.stopped or self.closing:
                raise RuntimeError("inactive background simulation")
            if len(self.queue) >= CAPACITY:
                self.stopped = True
                self.gate.notify()
                raise RuntimeError("background queue full")
            self.queue.append((time.monotonic_ns(), data))
            self.accepted += 1
            self.peak = max(self.peak, len(self.queue))
            self.gate.notify()

    def _run(self) -> None:
        try:
            while True:
                with self.gate:
                    self.gate.wait_for(lambda: self.closing or self.stopped or bool(self.queue))
                    if self.stopped or not self.queue:
                        break
                    posted, event = self.queue.popleft()
                begin = time.monotonic_ns()
                wait = begin - posted
                if wait > MAX_WAIT:
                    raise RuntimeError("stale observation")
                result = self.listener.feed(event)
                elapsed = time.monotonic_ns() - begin
                self.wait_ns = max(self.wait_ns, wait)
                self.work_ns = max(self.work_ns, elapsed)
                self.processed += 1
                if result:
                    self.emit(dict(event="simulation", queue_ns=wait, work_ns=elapsed, **result))
        except BaseException as err:
            with self.gate:
                self.error = err
                self.stopped = True

    @contextmanager
    def running(self) -> Iterator[Background]:
        self.worker.start()
        try:
            yield self
        except BaseException:
            with self.gate:
                self.stopped = True
            raise
        finally:
            with self.gate:
                self.closing = True
                self.gate.notify()
            self.worker.join()
            self._check()
        if self.processed != self.accepted:
            raise RuntimeError("incomplete simulation queue")
