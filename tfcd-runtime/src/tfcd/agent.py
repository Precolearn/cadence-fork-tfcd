"""Foreground sensor-to-policy loop, with explicit durable progress and bounded rehearsal.

An external sender owns and resends everything newer than 'through'. Failed
sessions are terminal. Reopen the journal to determine durable progress before
retrying. No native actuators and no background sources.
"""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import BinaryIO

from . import imu
from .cross_room import STOP, Context
from .intake import Payload, Sink, Summary
from .intervals import GAP
from .journal import initialize, journal
from .lab import Lab
from .life_room import commit, receipt
from .living import LIVE, Life
from .motion_stream import MAX_LINE, emit

DEFAULT = 12
MAXIMUM = 60
BUDGET = 128


def checkpoint(interval: int, dirty: int, confirmed: bool, segment: bool) -> str:
    if confirmed:
        return "confirmed"
    if segment:
        return "segment"
    return "interval" if dirty >= interval else ""


def progress(lab: Lab) -> Payload:
    if lab.revoked:
        raise RuntimeError("reopen after failed commit")
    state = lab.mind.living
    if state and state.study.kind != LIVE:
        raise ValueError("separate live storage required")
    record = lab.owner.current
    return dict(
        through=state.through if state else -1,
        saved=state.study.cursor if state else 0,
        tick=record.tick,
        revision=record.generation,
        sha256=record.digest,
        physical_authority=False,
    )


class Learner:
    """Only one owner may advance the journal. Pending observations are not published."""

    def __init__(self, lab: Lab, sink: Sink, interval: int, practice: int):
        if (
            type(interval) is not int
            or not 1 <= interval <= MAXIMUM
            or type(practice) is not int
            or not 0 <= practice <= BUDGET
        ):
            raise ValueError("invalid durability or practice budget")
        self.lab = lab
        self.sink = sink
        self.interval = interval
        self.left = practice
        self.steps = self.commits = self.dirty = self.total = 0
        self.last = progress(lab)["through"]
        self.state = lab.mind.living
        self.closed = False

    def start(self) -> None:
        self.sink(dict(kind="start", interval=self.interval, practice=self.left, **progress(self.lab)))

    def save(self) -> None:
        if self.state is None or not self.dirty:
            raise RuntimeError("no observations")
        commit(self.lab, self.state)
        self.commits += 1
        self.dirty = 0

    def rehearse(self) -> None:
        # One policy decision at a durable boundary. Never read the public
        # recordings on behalf of a live stream. Do not retry after a stop.
        if not self.left or self.dirty or not self.state:
            return
        if self.state.study.kind != LIVE or self.state is not self.lab.mind.living:
            raise RuntimeError("unexpected learning source")
        c = Context(self.lab.mind)
        if not c.reader.known or c.choose().action in STOP:
            return
        event = self.lab.apply(dict(action="home", op="step", sha256=self.lab.owner.current.digest))[
            "event"
        ]
        self.steps += 1
        self.left = 0 if event["stop"] else self.left - 1
        self.state = self.lab.mind.living
        if not self.state or self.state.through != self.last:
            raise RuntimeError("policy changed the sensor clock")
        self.sink(dict(kind="policy", step=self.steps, event=event, **progress(self.lab)))

    def observe(self, item: Summary) -> None:
        if (
            self.closed
            or item.at_ns <= self.last
            or type(item.activity) is not int
            or not 0 <= item.activity <= 7
        ):
            raise ValueError("stale or invalid second")
        code = item.activity | (GAP if item.segment else 0)
        old = self.state
        if old is None:
            new = Life.create(live=True)
        elif old.study.pulse.sample(code)[1]:
            new = deepcopy(old)
        else:
            # A non-confirmation changes only time, cursor and the immutable debounce pair.
            new = replace(old, streams={LIVE: replace(old.study)})
        before = new.changes
        trial = new.listen(code, item.at_ns)
        self.last = item.at_ns
        self.dirty += 1
        self.total += 1
        self.state = new
        study = new.study
        p = study.prediction()
        changed = new.changes != before
        reason = checkpoint(self.interval, self.dirty, changed, item.segment)
        if reason:
            self.save()
        self.sink(
            dict(
                kind="durable" if reason else "seen",
                reason=reason,
                frame=item.number,
                at_ns=item.at_ns,
                second=study.cursor,
                mask=item.activity,
                segment=item.segment,
                discarded=item.discarded,
                stable=study.pulse.stable,
                changes=new.changes,
                confirmed=study.history[-1]._asdict() if changed else None,
                predict=p.likely if p else None,
                order=study.ideas.predict() if p else None,
                trial=receipt(new, trial) if trial else None,
                uncommitted=self.dirty,
                **progress(self.lab),
            )
        )
        if reason:
            self.rehearse()

    def close(self) -> None:
        if self.closed:
            raise RuntimeError("receiver already closed")
        self.closed = True
        if self.dirty:
            self.save()
            self.sink(dict(kind="durable", reason="eof", uncommitted=0, **progress(self.lab)))
        if self.total:
            while self.left:
                prior = self.steps
                self.rehearse()
                if self.steps == prior:
                    break


def take(source: BinaryIO, amount: int) -> bytes:
    block = source.read(amount)
    if not isinstance(block, bytes) or len(block) > amount:
        raise ValueError("blocking byte stream required")
    if not block or len(block) == amount:
        return block
    # A blocking pipe or a short final block need not be record-aligned.
    result = bytearray(block)
    while len(result) < amount:
        tail = source.read(amount - len(result))
        if not isinstance(tail, bytes) or len(tail) > amount - len(result):
            raise ValueError("blocking byte stream required")
        if not tail:
            break
        result.extend(tail)
    return bytes(result)


def serve(
    lab: Lab,
    source: BinaryIO,
    *,
    packed: bool = False,
    receipts: bool = False,
    interval: int = DEFAULT,
    practice: int = 0,
    sink: Sink = emit,
) -> None:
    learner = Learner(lab, sink, interval, practice)
    window = imu.Window(learner.last)
    encoder = imu.Encoder(learner.last)
    frames = markers = discarded = waiting = additions = early = 0
    learner.start()
    if packed and take(source, len(imu.HEADER)) != imu.HEADER:
        raise ValueError("invalid packed stream header")
    while True:
        if packed:
            block = take(source, imu.RECORD.size if receipts else window.room)
            if not block:
                break
        else:
            line = source.readline(MAX_LINE + 1)
            if not line:
                break
            block = encoder.encode(line)
            if not block:
                markers += 1
                if receipts:
                    sink(
                        dict(
                            kind="marker",
                            frame=frames,
                            at_ns=window.last,
                            pending=window.pending,
                            **progress(lab),
                        )
                    )
                continue
        reply = window.feed(block)
        frames += len(block) // imu.RECORD.size
        discarded += reply.dropped
        waiting += reply.dropped
        additions += reply.additions
        early += reply.early
        if reply.mask == imu.PENDING:
            if receipts:
                sink(
                    dict(
                        kind="partial",
                        frame=frames,
                        at_ns=window.last,
                        pending=reply.pending,
                        **progress(lab),
                    )
                )
        else:
            learner.observe(Summary(frames, reply.stamp, reply.mask, bool(reply.first), waiting))
            waiting = 0
    learner.close()
    sink(
        dict(
            kind="end",
            frames=frames,
            markers=markers,
            seconds=learner.total,
            commits=learner.commits,
            steps=learner.steps,
            incomplete=window.pending,
            discarded=discarded,
            trailing_cut=encoder.cut,
            additions=additions,
            early=early,
            **progress(lab),
        )
    )


def main() -> int:
    p = argparse.ArgumentParser(
        description="接收三處 25 Hz 加速度，累積同一份本機記憶。只有 through 以前（含）的資料已存檔。"
    )
    p.add_argument("--store", type=Path, help="感測專用的本機 POSIX 私人目錄")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--packed", action="store_true", help="輸入為 TFCDI001 二進位串流，預設為 JSONL")
    mode.add_argument("--encode", action="store_true", help="只把 JSONL 轉為 TFCDI001，從標準輸出送出")
    mode.add_argument("--status", action="store_true", help="查詢既有目錄上次提交的位置")
    p.add_argument(
        "--interval",
        type=int,
        help="每 1 到 60 個完整感測秒存檔，預設 12。確認變化、新段及正常結束也會存檔。",
    )
    p.add_argument(
        "--practice",
        type=int,
        help="額外授權 0 到 128 步自主研習（模擬教學與三燈）。預設 0，遇到停止條件即結束演練。",
    )
    p.add_argument("--receipts", action="store_true", help="未滿一秒也回報暫收進度")
    a = p.parse_args()
    if a.encode == bool(a.store):
        p.error("接收和查詢必須指定 --store，轉檔不使用目錄")
    if (a.encode or a.status) and (a.interval is not None or a.practice is not None or a.receipts):
        p.error("查詢和轉檔不使用接收選項")
    interval = DEFAULT if a.interval is None else a.interval
    practice = 0 if a.practice is None else a.practice
    if not 1 <= interval <= MAXIMUM or not 0 <= practice <= BUDGET:
        p.error("超過存檔或演練範圍")
    try:
        if a.encode:
            if sys.stdout.isatty():
                p.error("請用管線或檔案接收二進位資料")
            imu.encode(sys.stdin.buffer, sys.stdout.buffer)
            return 0
        root = a.store
        if not a.status and not root.exists():
            root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            initialize(root)
        with journal(root) as owner:
            lab = Lab(owner, 200)
            if a.status:
                emit(dict(kind="status", **progress(lab)))
            else:
                serve(
                    lab,
                    sys.stdin.buffer,
                    packed=a.packed,
                    receipts=a.receipts,
                    interval=interval,
                    practice=practice,
                )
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
        message = (
            "轉檔中止，請檢查來源並保留未確認的資料。"
            if a.encode
            else "接收或查詢失敗。請用 --status 核對 through，再重送其後的原始資料和分段標記。"
        )
        print(message, type(error).__name__, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
