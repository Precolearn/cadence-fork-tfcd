"""One foreground sensor stream, with an optional read-only local display during intake."""

from __future__ import annotations

import sys
from threading import Thread
from typing import Any, BinaryIO

from . import edge, imu
from .agent import Learner, progress, take
from .field_order import AnyOrderEncoder
from .intake import Sink, Summary
from .lab import Lab, launch_address, server, show_local
from .motion_stream import MAX_LINE, emit


class Receiver:
    """Own the writer. An HTTP viewer never modifies the model while a source is present."""

    def __init__(self, lab: Lab, mode: str, practice: int, interval: int, sink: Sink):
        if mode not in ("packed", "jsonl", "edge") or lab.inlet or lab.example or lab.monitor is not None:
            raise ValueError("invalid source selection")
        if mode == "edge" and interval != edge.LIMIT:
            raise ValueError("inconsistent delivery boundary")
        self.lab = lab
        self.packed = mode == "packed"
        self.sink = sink
        self.events: list[dict[str, Any]] = []
        self.learner = Learner(lab, self.events.append, interval, practice)
        self.window = imu.Window(self.learner.last)
        self.encoder = AnyOrderEncoder(self.learner.last) if mode == "jsonl" else None
        self.packet_tail = 0
        self.batches = 0
        self.count = self.markers = self.dropped = self.residue = 0
        self.additions = self.early = 0
        self.started = False
        self.lessons: list[dict[str, str]] = []
        self.epoch = 0
        self.mode = mode
        with lab.lock:
            self.update(True)

    def update(self, active: bool, failed: bool = False) -> None:
        for event in self.events:
            if event["kind"] == "policy":
                item = event["event"]
                self.lessons = [*self.lessons[-2:], dict(title=item["title"], text=item["text"])]
        r = self.learner
        self.epoch += 1
        self.lab.monitor = dict(
            active=active,
            failed=failed,
            format=self.mode,
            epoch=self.epoch,
            frames=self.count,
            observed=r.total,
            uncommitted=r.dirty,
            commits=r.commits,
            discarded=self.dropped,
            pending=self.pending,
            batches=self.batches,
            steps=r.steps,
            lessons=self.lessons,
        )
        self.lab.updated.notify_all()

    def deliver(self) -> None:
        for event in self.events:
            self.sink(event)
        self.events.clear()

    @property
    def pending(self) -> int:
        return self.packet_tail if self.mode == "edge" else self.window.pending

    def accept(self, p: edge.Packet) -> None:
        with self.lab.lock:
            for sample in p.rows:
                self.learner.observe(sample)
            self.packet_tail = p.pending
            self.count = p.frames
            self.batches += 1
            self.dropped += p.discarded
            self.additions += p.additions
            self.early += p.early
            if p.cause != edge.END:
                if self.learner.dirty or edge.position(self.lab) != p.cursor:
                    raise RuntimeError("sensor filter and journal disagree")
                self.update(True)
        if p.cause != edge.END:
            self.deliver()

    def run(self, source: BinaryIO) -> None:
        if self.started:
            raise RuntimeError("closed receiver")
        self.started = True
        try:
            self.learner.start()
            self.deliver()
            if self.packed and take(source, len(imu.HEADER)) != imu.HEADER:
                raise ValueError("bad transport header")
            batches = edge.Reader(source, edge.position(self.lab)) if self.mode == "edge" else None
            while True:
                if batches is not None:
                    self.accept(batches.receive())
                    if batches.done:
                        break
                    continue
                if self.encoder:
                    line = source.readline(MAX_LINE + 1)
                    if not line:
                        break
                    packet = self.encoder.encode(line)
                    if not packet:
                        self.markers += 1
                        continue
                else:
                    packet = take(source, imu.RECORD.size)
                    if not packet:
                        break
                result = self.window.feed(packet)
                self.count += 1
                self.additions += result.additions
                self.early += result.early
                self.dropped += result.dropped
                self.residue += result.dropped
                if result.mask == imu.PENDING:
                    continue
                sample = Summary(self.count, result.stamp, result.mask, bool(result.first), self.residue)
                self.residue = 0
                with self.lab.lock:
                    self.learner.observe(sample)
                    self.update(True)
                # A slow terminal or pipe must not hold the control lock.
                self.deliver()
            with self.lab.lock:
                self.learner.close()
                if batches is not None and edge.position(self.lab) != batches.position:
                    raise RuntimeError("unexpected final state")
                self.events.append(
                    dict(
                        kind="end",
                        frames=self.count,
                        markers=self.markers,
                        seconds=self.learner.total,
                        commits=self.learner.commits,
                        steps=self.learner.steps,
                        incomplete=self.pending,
                        discarded=self.dropped,
                        trailing_cut=bool(self.encoder and self.encoder.cut),
                        additions=self.additions,
                        early=self.early,
                        **progress(self.lab),
                    )
                )
                self.update(False)
            self.deliver()
        except BaseException:
            with self.lab.lock:
                self.update(False, True)
            raise


def start(
    lab: Lab,
    mode: str,
    practice: int,
    interval: int,
    *,
    timing: bool,
    retain: bool,
    web: bool,
    browser: bool,
    port: int,
) -> int:
    try:
        if not 0 <= practice <= 128 or not 1 <= interval <= 60:
            raise ValueError("invalid budget")
        progress(lab)
        for action, on in (("chronicle", retain), ("timing", timing)):
            if on:
                lab.apply(dict(action=action, op="enable", sha256=lab.owner.current.digest))
        receiver = Receiver(lab, mode, practice, interval, emit)
        if not (web or browser):
            receiver.run(sys.stdin.buffer)
            return 0
        with server(lab, port) as app:
            serve = Thread(target=app.serve_forever, kwargs=dict(poll_interval=0.1))
            serve.start()
            try:
                print("TFCD " + launch_address(app.server_port, listen=True), file=sys.stderr, flush=True)
                if browser:
                    Thread(target=show_local, args=(app.server_port, False, True), daemon=True).start()
                receiver.run(sys.stdin.buffer)
                print("感測結束，頁面可繼續使用。按 Ctrl+C 關閉。", file=sys.stderr, flush=True)
                serve.join()
            finally:
                app.shutdown()
                serve.join()
        return 0
    except KeyboardInterrupt:
        print("已停止。請按最後已存的時間戳補送未完成部分。", file=sys.stderr, flush=True)
        return 130
    except (
        ValueError,
        OSError,
        RuntimeError,
        ArithmeticError,
        KeyError,
        RecursionError,
        TypeError,
    ) as exc:
        print("無法繼續接收。請重開並核對已存位置。", type(exc).__name__, file=sys.stderr, flush=True)
        return 2
