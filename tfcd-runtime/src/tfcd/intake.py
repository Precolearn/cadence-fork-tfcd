"""A bounded, single-writer life stream with distinct volatile and durable receipts.

Only the foreground reads and prints. One background job owns a lab exclusively.
No raw samples cross that boundary. A slow writer stops input when four complete
windows are outstanding. The caller must retain input up to a durable receipt.
"""

from __future__ import annotations

import argparse
import os
import select
import sys
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .cutoff import ActivityWindow
from .intervals import GAP
from .journal import initialize, journal
from .lab import Lab
from .life_room import commit, receipt
from .living import LIVE, Life
from .motion_stream import MAX_LINE, decode, emit

LIMIT = 4
Payload = dict[str, Any]
Sink = Callable[[Payload], None]


@dataclass(frozen=True, slots=True)
class Summary:
    number: int
    at_ns: int
    activity: int
    segment: bool
    discarded: int


class Sensor:
    def __init__(self, through: int):
        self.window = ActivityWindow()
        self.window.last = through
        self.cut = through < 0
        self.dropped = 0
        self.lines = 0

    def accept(self, line: bytes) -> Summary | None:
        data = decode(line)
        self.lines += 1
        prev = self.window.n
        if set(data) == {"segment"} and data["segment"] is True:
            self.cut = True
            self.dropped += prev
            self.window.clear()
            return None
        mask, gap = self.window.append(data)
        if gap:
            self.cut = True
            self.dropped += prev
        if mask is None:
            return None
        item = Summary(self.lines, self.window.last, mask, self.cut, self.dropped)
        self.dropped = 0
        self.cut = False
        return item


def save(lab: Lab, item: Summary) -> Payload:
    # Distinct tentative state, even if an operation raises before the store is synced.
    old = lab.mind.living
    learner = deepcopy(old) if old else Life.create(live=True)
    trial = learner.listen(item.activity | (GAP if item.segment else 0), item.at_ns)
    commit(lab, learner)
    current = lab.owner.current
    study = learner.study
    prediction = study.prediction()
    return dict(
        kind="durable",
        line=item.number,
        at_ns=item.at_ns,
        second=study.cursor,
        mask=item.activity,
        segment=item.segment,
        discarded=item.discarded,
        changes=learner.changes,
        stable=study.pulse.stable,
        predict=prediction.likely if prediction else None,
        order=study.ideas.predict() if prediction else None,
        trial=receipt(learner, trial) if trial else None,
        tick=current.tick,
        revision=current.generation,
        sha256=current.digest,
        physical_authority=False,
    )


class Inbox:
    """A single pending future. Do not launch its successor if it fails."""

    def __init__(self, lab: Lab, pool: ThreadPoolExecutor, sink: Sink, notify: int):
        state = lab.mind.living
        if state and state.study.kind != LIVE:
            raise ValueError("separate live storage required")
        self.lab = lab
        self.pool = pool
        self.sink = sink
        self.notify = notify
        self.pending: deque[Summary] = deque()
        self.work: Future[Payload] | None = None
        self.through = state.through if state else -1
        self.sensor = Sensor(self.through)
        self.count = self.peak = 0

    def signal(self, _future: Future[Payload]) -> None:
        os.write(self.notify, b"1")

    def start(self) -> None:
        current = self.lab.owner.current
        self.sink(
            dict(
                kind="start",
                through=self.through,
                revision=current.generation,
                sha256=current.digest,
                limit=LIMIT,
                physical_authority=False,
            )
        )

    def launch(self) -> None:
        if self.work is None and self.pending:
            self.work = self.pool.submit(save, self.lab, self.pending[0])
            self.work.add_done_callback(self.signal)

    def receive(self, line: bytes) -> None:
        if len(self.pending) >= LIMIT:
            raise RuntimeError("must wait for a commit")
        item = self.sensor.accept(line)
        if item is not None:
            self.pending.append(item)
        self.peak = max(self.peak, len(self.pending))
        w = self.sensor.window
        # Never advertise the new through position before the worker acknowledges sync.
        self.sink(
            dict(
                kind="volatile",
                line=self.sensor.lines,
                at_ns=w.last,
                pending=w.n,
                queued=len(self.pending),
                complete=item is not None,
                through=self.through,
                physical_authority=False,
            )
        )
        self.launch()

    def committed(self) -> None:
        if self.work is None:
            raise RuntimeError("missing commit")
        result = self.work.result()
        current = self.pending.popleft()
        if (
            result["at_ns"] != current.at_ns
            or result["line"] != current.number
            or current.at_ns <= self.through
        ):
            raise RuntimeError("out of order reply")
        self.sink(result)
        self.work = None
        self.count += 1
        self.through = current.at_ns
        self.launch()

    def finish(self) -> None:
        if self.work is not None or self.pending:
            raise RuntimeError("unfinished writes")
        self.sink(
            dict(
                kind="end",
                lines=self.sensor.lines,
                through=self.through,
                commits=self.count,
                peak=self.peak,
                pending=self.sensor.window.n,
                discarded=self.sensor.dropped,
                segment=self.sensor.cut,
                physical_authority=False,
            )
        )


def drive(fd: int, wake: int, box: Inbox) -> None:
    # Prioritise completed work even if the producer never closes its descriptor.
    # Only poll stdin when we have room. No timer or spin while idle.
    ready = select.poll()
    ready.register(wake, select.POLLIN)
    waiting = select.poll()
    waiting.register(wake, select.POLLIN)
    waiting.register(fd, select.POLLIN)
    buf = bytearray()
    eof = False
    box.start()
    while True:
        if box.work is not None and ready.poll(0):
            if os.read(wake, 1) != b"1":
                raise RuntimeError("commit notification closed")
            box.committed()
            continue
        if len(box.pending) == LIMIT:
            ready.poll()
            continue
        split = buf.find(b"\n")
        if split >= 0 or (eof and buf):
            size = split + 1 if split >= 0 else len(buf)
            row = bytes(buf[:size])
            del buf[:size]
            box.receive(row)
            continue
        # A valid final record can lack the trailing newline.
        if len(buf) > MAX_LINE:
            raise ValueError("input too long")
        if eof:
            if not box.pending:
                box.finish()
                return
            ready.poll()
            continue
        events = dict(waiting.poll())
        if wake in events:
            continue
        data = os.read(fd, MAX_LINE + 1 - len(buf))
        if data:
            buf.extend(data)
        else:
            eof = True


def serve(lab: Lab, fd: int, sink: Sink = emit) -> None:
    wake, notify = os.pipe()
    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tfcd-life") as pool:
            drive(fd, wake, Inbox(lab, pool, sink, notify))
    finally:
        os.close(notify)
        os.close(wake)


def main() -> int:
    p = argparse.ArgumentParser(
        description="三處 25 Hz 加速度串流。volatile 表示暫收，durable 才已提交。"
    )
    p.add_argument("--store", type=Path, required=True, help="串流專用的本機私人目錄")
    options = p.parse_args()
    root = options.store
    try:
        if not root.exists():
            root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            initialize(root)
        with journal(root) as writer:
            serve(Lab(writer, 200), sys.stdin.fileno())
        return 0
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        RecursionError,
        OverflowError,
    ) as error:
        print(
            f"接收停止。先重開核對 through，再重送未提交的資料。{type(error).__name__}", file=sys.stderr
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
