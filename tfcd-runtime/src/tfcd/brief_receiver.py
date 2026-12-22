"""Report every sensor second, including provisional progress between journal commits."""

from __future__ import annotations

from typing import BinaryIO

from . import brief, edge
from .agent import DEFAULT, progress
from .intake import Sink
from .lab import Lab
from .monitor import Receiver
from .motion_stream import emit


class Immediate(Receiver):
    def __init__(self, lab: Lab, practice: int = 0, interval: int = DEFAULT, sink: Sink = emit):
        with lab.lock:
            super().__init__(lab, "packed", practice, interval, sink)
            self.mode = "brief"
            self.update(True)

    @property
    def pending(self) -> int:
        return self.packet_tail

    def observe(self, packet: edge.Packet) -> None:
        with self.lab.lock:
            for row in packet.rows:
                self.learner.observe(row)
                study = self.learner.state
                if (
                    study is None
                    or study.through != packet.cursor.through
                    or study.study.cursor != packet.cursor.saved
                    or study.study.pulse != packet.cursor.pulse
                ):
                    raise RuntimeError("inconsistent observed position")
            self.count = packet.frames
            self.packet_tail = packet.pending
            self.dropped += packet.discarded
            self.additions += packet.additions
            self.early += packet.early
            self.batches += 1
            if packet.cause == edge.END:
                self.learner.close()
                self.events.append(
                    dict(
                        kind="end",
                        frames=self.count,
                        markers=0,
                        seconds=self.learner.total,
                        commits=self.learner.commits,
                        steps=self.learner.steps,
                        incomplete=self.pending,
                        discarded=self.dropped,
                        trailing_cut=False,
                        additions=self.additions,
                        early=self.early,
                        **progress(self.lab),
                    )
                )
            if not self.learner.dirty and edge.position(self.lab) != packet.cursor:
                raise RuntimeError("inconsistent durable position")
            self.update(packet.cause != edge.END)
        self.deliver()

    def run(self, source: BinaryIO) -> None:
        if self.started:
            raise RuntimeError("closed receiver")
        self.started = True
        try:
            self.learner.start()
            self.deliver()
            reader = brief.Reader(source, edge.position(self.lab))
            while not reader.done:
                self.observe(reader.receive())
        except BaseException:
            with self.lab.lock:
                self.update(False, True)
            raise
