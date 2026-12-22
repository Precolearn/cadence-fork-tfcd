"""Explicit foreground uploads to the same live learner as the command line.

One in-memory sender at a time. Each request supplies complete transport records.
Only the small native accumulator and counters survive requests. Acknowledgement
of a byte offset is never authority to discard samples newer than through_ns.
"""

from __future__ import annotations

import base64
import hashlib
import secrets
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from . import imu
from .artifacts import DATA
from .cross_room import summary as trial_summary
from .field_order import AnyOrderEncoder
from .living import LIVE
from .motion_stream import MAX_LINE
from .timing_room import inspect_timing

if TYPE_CHECKING:
    from .intake import Summary
    from .lab import Lab

MAX_BLOCK = 196608
MAX_PACKETS = 1200
TTL = 150
SECONDS = 1024
DEMO_SHA = "d72c95caef3be4a3ce077da41241a214efb8398d85df1c1f40409c5b2fd754c2"
BATCH = 25 * imu.RECORD.size


@lru_cache(maxsize=1)
def demo_data() -> bytes:
    content = (DATA / "listen.bin").read_bytes()
    if hashlib.sha256(content).hexdigest() != DEMO_SHA:
        raise RuntimeError("modified demo input")
    if len(content) != SECONDS * BATCH:
        raise RuntimeError("invalid demo size")
    return content


@dataclass(slots=True)
class Counts:
    packets: int = 0
    skipped: int = 0
    markers: int = 0
    dropped: int = 0
    waiting: int = 0
    complete: int = 0
    transactions: int = 0
    steps: int = 0
    confirmed: int = 0
    boundary: int = 0


class Inlet:
    def __init__(self, lab: Lab, mode: str, resend: bool, practice: int):
        state = lab.mind.living
        if state and state.study.kind != LIVE:
            raise ValueError("public store")
        if (
            not isinstance(mode, str)
            or mode not in (("example",) if lab.example else ("packed", "jsonl"))
            or type(resend) is not bool
            or type(practice) is not int
            or practice not in (0, 48)
            or (mode == "example" and resend)
        ):
            raise ValueError("invalid input mode")
        self.mode = mode
        self.serial = secrets.token_hex(16)
        self.next = 0
        self.expected = lab.owner.current.digest
        self.idle = time.monotonic()
        self.through = state.through if state else -1
        self.pending = imu.Window(self.through)
        self.resend = imu.Window() if resend else None
        self.encoder = (
            AnyOrderEncoder(-1 if resend else self.through)
            if mode == "jsonl"
            else imu.Encoder(self.through)
        )
        self.count = Counts()
        self.left = practice
        self.offset = 0
        if mode == "example":
            self.offset = state.study.cursor if state else 0
            if self.offset >= SECONDS or self.through != (
                self.offset * 10**9 - 40_000_000 if self.offset else -1
            ):
                raise ValueError("demo cannot resume this timeline")

    def chunk(self, body: dict[str, Any]) -> tuple[bytes, bool]:
        common = {"action", "op", "sha256", "serial", "index"}
        if self.mode == "example":
            span = body["seconds"]
            if set(body) != common | {"seconds"} or type(span) is not int or not 1 <= span <= 48:
                raise ValueError("invalid example range")
            stop = min(SECONDS, self.offset + span)
            block = demo_data()[self.offset * BATCH : stop * BATCH]
            self.offset = stop
            return block, stop == SECONDS
        final = body["final"]
        raw = body["data"]
        if (
            set(body) != common | {"final", "data"}
            or type(final) is not bool
            or not isinstance(raw, str)
            or not 0 < len(raw) <= 4 * ((MAX_BLOCK + 2) // 3)
        ):
            raise ValueError("invalid upload")
        decoded = base64.b64decode(raw, validate=True)
        if not 0 < len(decoded) <= MAX_BLOCK:
            raise ValueError("invalid input length")
        if self.mode == "packed" and self.next == 0:
            if not decoded.startswith(imu.HEADER):
                raise ValueError("missing header")
            decoded = decoded[len(imu.HEADER) :]
        return decoded, final

    def decode(self, block: bytes, final: bool) -> list[Summary]:
        from .intake import Summary

        frames = []
        if self.mode == "jsonl":
            if not block.endswith(b"\n") and not final:
                raise ValueError("send complete lines")
            lines = block.split(b"\n")
            if lines[-1] == b"":
                lines.pop()
            if len(lines) > MAX_PACKETS:
                raise ValueError("too many lines")
            for i, line in enumerate(lines):
                if i + 1 < len(lines) or block.endswith(b"\n"):
                    line += b"\n"
                if len(line) > MAX_LINE:
                    raise ValueError("oversize line")
                if p := self.encoder.encode(line):
                    frames.append(p)
                else:
                    self.count.markers += 1
        else:
            n = imu.RECORD.size
            if len(block) % n or len(block) // n > MAX_PACKETS:
                raise ValueError("unaligned packet chunk")
            frames = [block[i : i + n] for i in range(0, len(block), n)]
        out = []
        for packet in frames:
            self.count.packets += 1
            if self.resend:
                stamp = imu.RECORD.unpack(packet)[0]
                if stamp <= self.through:
                    self.resend.feed(packet)
                    self.count.skipped += 1
                    continue
                self.resend = None
            r = self.pending.feed(packet)
            self.count.dropped += r.dropped
            self.count.waiting += r.dropped
            if r.mask != imu.PENDING:
                out.append(
                    Summary(self.count.packets, r.stamp, r.mask, bool(r.first), self.count.waiting)
                )
                self.count.waiting = 0
        return out

    def consume(self, lab: Lab, request: dict[str, Any]) -> dict[str, Any]:
        # Deferred import: the command line builds a Lab too.
        from .agent import Learner

        block, final = self.chunk(request)
        observations = self.decode(block, final)
        receipts: list[dict[str, Any]] = []
        # Validate the entire chunk before the first possible write.
        receiver = Learner(lab, receipts.append, 12, self.left)
        for sample in observations:
            receiver.observe(sample)
        if final:
            receiver.close()
        elif receiver.dirty:
            receiver.save()
        self.left = receiver.left
        self.next += 1
        self.idle = time.monotonic()
        self.expected = lab.owner.current.digest
        self.count.complete += receiver.total
        self.count.transactions += receiver.commits
        self.count.steps += receiver.steps
        self.count.boundary += sum(int(r.segment) for r in observations)
        self.count.confirmed += sum(int(r.get("confirmed") is not None) for r in receipts)
        actions = [
            dict(title=r["event"]["title"], text=r["event"]["text"], stop=r["event"]["stop"])
            for r in receipts
            if r["kind"] == "policy"
        ]
        if final:
            lab.inlet = None
        return dict(
            **status(lab), done=final, sequence=self.next, progress=self.progress(), lessons=actions
        )

    def progress(self) -> dict[str, Any]:
        c = self.count
        return dict(
            frames=c.packets,
            skipped=c.skipped,
            markers=c.markers,
            discarded=c.dropped,
            complete=c.complete,
            pending=self.pending.pending,
            cut=self.encoder.cut,
            commits=c.transactions,
            steps=c.steps,
            changes=c.confirmed,
            segments=c.boundary,
            index=self.next,
        )


def status(lab: Lab) -> dict[str, Any]:
    record = lab.owner.current
    s = lab.mind.living
    public = bool(s and s.study.kind != LIVE)
    live = None if public else s
    x = live.study if live else None
    prediction = x.prediction() if x else None
    log = lab.mind.chronicle
    archive = lab.mind.crossings
    return dict(
        sha256=record.digest,
        physical_authority=False,
        active=lab.inlet is not None,
        example=SECONDS if lab.example else 0,
        public=public,
        device=lab.monitor,
        saved=x.cursor if x else 0,
        through_ns=str(live.through) if live else "-1",
        stable=x.pulse.stable if x else None,
        seen=x.pulse.seen if x else None,
        changes=live.changes if live else 0,
        prior_trial=trial_summary(archive.episodes[-1])
        if live and archive and archive.episodes
        else None,
        likely=prediction.likely if prediction else None,
        entries=[
            dict(at=f.at, value=f.value, first=f.predicted is None, predicted=f.predicted)
            for f in x.history
        ]
        if x
        else [],
        pages=[dict(at=page.at, rule=page.rule) for page in live.pages[-4:]] if live else [],
        chronicle=dict(retained=log.size, discarded=log.dropped, used=len(log.data)) if log else None,
        timing=inspect_timing(s, lab.mind.timing),
        size=len(record.data),
    )


def exchange(lab: Lab, request: dict[str, Any]) -> dict[str, Any]:
    op = request["op"]
    session = lab.inlet
    if session and (
        time.monotonic() - session.idle > TTL or session.expected != lab.owner.current.digest
    ):
        session = lab.inlet = None
    if op == "open" and set(request) == {"action", "op"}:
        return status(lab)
    if op == "watch" and set(request) == {"action", "op", "epoch"}:
        epoch = request["epoch"]
        if (
            lab.monitor is None
            or type(epoch) is not int
            or epoch < 0
            or epoch > lab.monitor["epoch"]
            or lab.watchers >= 3
        ):
            raise ValueError("invalid monitor request")
        lab.watchers += 1
        try:
            lab.updated.wait_for(
                lambda: lab.monitor is None or not lab.monitor["active"] or lab.monitor["epoch"] != epoch,
                timeout=6,
            )
        finally:
            lab.watchers -= 1
        if lab.revoked:
            raise RuntimeError("failed commit")
        return status(lab)
    if lab.monitor and lab.monitor["active"]:
        raise ValueError("exclusive foreground sensor")
    if request["sha256"] != lab.owner.current.digest:
        raise ValueError("stale input state")
    if op == "begin" and set(request) == {"action", "op", "sha256", "format", "resend", "practice"}:
        if session:
            raise ValueError("another sender holds this stream")
        lab.inlet = Inlet(lab, request["format"], request["resend"], request["practice"])
        lab.monitor = None
        return dict(**status(lab), serial=lab.inlet.serial, progress=lab.inlet.progress())
    if op == "dismiss" and set(request) == {"action", "op", "sha256", "confirm"}:
        if request["confirm"] != "停止暫收":
            raise ValueError("confirmed discard required")
        lab.inlet = None
        return status(lab)
    if (
        not session
        or request.get("serial") != session.serial
        or type(request.get("index")) is not int
        or request["index"] != session.next
    ):
        raise ValueError("wrong transfer or repeated block")
    if op == "cancel" and set(request) == {"action", "op", "sha256", "serial", "index"}:
        lab.inlet = None
        return dict(**status(lab), done=True, progress=session.progress())
    if op != "feed":
        raise ValueError("unknown receiver command")
    try:
        return session.consume(lab, request)
    except Exception:
        # The window may have advanced, so never continue a failed upload.
        lab.inlet = None
        raise
