"""25 Hz acceleration stream. One question per twenty complete seconds. No actuator interface."""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from .field import read_frame, word_ok
from .grove import CAP, CHUNK, PER_WORD
from .ingest import queued_lines
from .journal import MAX_PAYLOAD, Journal, Record, initialize, journal
from .landmarks import Anchors
from .motion_data import FILES, foundation, prompt
from .movement import CHANNELS, SECOND, Code, describe, quantize
from .scout import Choice, Reader, Teacher, choose

SCHEMA = "tfcd.motion.local.v1"
MAX_LINE = 2048


def unique(fields: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for k, v in fields:
        if k in result:
            raise ValueError("duplicate key")
        result[k] = v
    return result


def decode(raw: bytes) -> dict[str, Any]:
    if not 0 < len(raw) <= MAX_LINE:
        raise ValueError("input too long")
    value = json.loads(raw.decode("utf8"), object_pairs_hook=unique)
    if type(value) is not dict:
        raise ValueError("expected one object")
    return value


class Collector:
    def __init__(self) -> None:
        self.last = -1
        self.rows: list[list[list[float]]] = []
        self.begin = 0

    def clear(self) -> None:
        self.rows.clear()

    def append(self, frame: dict[str, Any]) -> tuple[Code | None, bool]:
        stamp, data, gap = read_frame(frame, CHANNELS, self.last)
        if gap:
            self.clear()
        self.last = stamp
        if not self.rows:
            self.begin = stamp
        self.rows.append(data)
        if len(self.rows) < SECOND:
            return None, gap
        samples = quantize(np.asarray(self.rows, dtype=np.float64))
        self.clear()
        return describe(samples), gap


def calibration(lines: Iterable[bytes]) -> Teacher:
    """Measure three full seconds per posture on the user's device, without writing raw values."""
    source = foundation()
    base = source.landmarks
    if not base:
        raise ValueError("missing origin")
    stream = iter(lines)
    samples = []
    for name in base.names:
        if decode(next(stream, b"")) != {"reference": name}:
            raise ValueError("expected calibration segment " + name)
        gather = Collector()
        for _ in range(3 * SECOND):
            row, gap = gather.append(decode(next(stream, b"")))
            if gap:
                raise ValueError("interrupted calibration")
            if row is not None:
                samples.append((name, row))
    if next(stream, None) is not None:
        raise ValueError("extra rows after calibration")
    points = Anchors.learn(base.names, tuple(samples))
    axes = [tuple(v for j, v in enumerate(row) if j % 10 >= 7) for row in points.points[:3]]
    if len(set(axes)) != 3:
        raise ValueError("duplicate reference posture")
    return Teacher(source.donors, points)


def packed(reader: Reader) -> bytes:
    anchor = reader.teacher.landmarks
    value = dict(
        schema=SCHEMA,
        origin=FILES["motion.json"] if anchor else None,
        references=anchor.points if anchor else None,
        examples=reader.lessons,
    )
    body = json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()
    if len(body) > MAX_PAYLOAD:
        raise ValueError("motion memory full")
    return body


def unpack(data: bytes) -> Reader:
    try:
        if not 0 < len(data) <= MAX_PAYLOAD:
            raise ValueError("no initialized motion memory")
        v = json.loads(data)
        if v["schema"] != SCHEMA or len(v["examples"]) > CAP * PER_WORD:
            raise ValueError("wrong motion memory")
        prior = Teacher()
        if v["origin"]:
            old = foundation()
            if v["origin"] != FILES["motion.json"] or not old.landmarks:
                raise ValueError("unknown calibration source")
            prior = Teacher(
                old.donors, Anchors(old.landmarks.names, tuple(tuple(t) for t in v["references"]))
            )
        reader = Reader.build(prior, tuple((w, tuple(t)) for w, t in v["examples"]))
        if data != packed(reader):
            raise ValueError("noncanonical motion memory")
        return reader
    except (TypeError, KeyError, ValueError, RecursionError) as error:
        raise ValueError("invalid motion memory") from error


def start(path: Path, reader: Reader) -> None:
    data = packed(reader)
    unpack(data)
    initialize(path)
    with journal(path) as owner:
        owner.publish(1, data)


def questions(batch: tuple[Choice, ...], reader: Reader) -> tuple[dict[str, Any], Choice]:
    receipt = choose(batch, reader.lessons)
    item = batch[receipt.slot]
    return dict(
        slot=receipt.slot,
        from_ns=item.at_ns,
        guess=item.outcome.label,
        reasons=dict(
            difference=receipt.novelty,
            neighborhood=receipt.spread,
            margin=receipt.votes,
            score=receipt.score,
        ),
    ), item


def guess(c: Choice) -> dict[str, Any]:
    y = c.outcome
    return dict(
        event="observation",
        from_ns=c.at_ns,
        guess=y.label,
        top=y.certain,
        second=y.rival,
        physical_authority=False,
    )


class Stream:
    """A single writer. An unanswered query expires at the next query, gap, or restart."""

    def __init__(self, owner: Journal, *, observe_only: bool = False) -> None:
        self.owner = owner
        self.reader = unpack(owner.current.data)
        self.committed = owner.current
        self.version = self.committed.digest
        self.training = False
        self.collector = Collector()
        self.observe_only = observe_only
        self.batch: tuple[Choice, ...] = ()
        self.pending: tuple[str, Choice] | None = None
        self.failed = False

    def reset(self) -> None:
        self.pending = None
        self.batch = ()
        self.collector.clear()

    def receipt(self) -> dict[str, Any]:
        return dict(
            sha256=self.version,
            tick=self.committed.tick,
            examples=len(self.reader.lessons),
            words=list(self.reader.forest.words),
            transfer=bool(self.reader.teacher.donors),
            physical_authority=False,
        )

    def check_answer(self, data: dict[str, Any]) -> Choice:
        if set(data) != {"reply", "word"} or not self.pending or self.pending[0] != data["reply"]:
            raise ValueError("stale or unknown question")
        if data["word"] is not None and (
            not word_ok(data["word"])
            or (data["word"] not in self.reader.forest.words and len(self.reader.forest.words) >= CAP)
        ):
            raise ValueError("invalid word or memory full")
        return self.pending[1]

    def build(self, old: Choice, word: str) -> tuple[Reader, Record]:
        revised = self.reader.learned(old, word)
        body = packed(revised)
        stored = self.owner.publish(self.committed.tick + 1, body)
        return revised, stored

    def answer(self, data: dict[str, Any]) -> dict[str, Any]:
        old = self.check_answer(data)
        word = data["word"]
        if word is None:
            self.pending = None
            return dict(event="skipped", **self.receipt())
        self.failed = True
        revised, stored = self.build(old, word)
        return self.install(old, word, revised, stored)

    def install(self, old: Choice, word: str, revised: Reader, stored: Record) -> dict[str, Any]:
        if self.owner.current is not stored or stored.parent.hex() != self.version:
            self.failed = True
            raise RuntimeError("motion publication moved")
        cleared = len(self.batch)
        self.batch = ()
        self.committed = stored
        self.version = stored.digest
        self.reader = revised
        self.pending = None
        self.failed = False
        self.training = False
        return dict(
            event="learned",
            reset_questions=cleared,
            word=word,
            from_ns=old.at_ns,
            prior=old.outcome.label,
            replayed=revised.forest.vote(old.code).label,
            **self.receipt(),
        )

    def accept(self, data: dict[str, Any]) -> dict[str, Any] | None:
        if self.failed or (not self.training and self.owner.current is not self.committed):
            raise RuntimeError("reopen the motion memory")
        if isinstance(data, dict) and "reply" in data:
            return self.answer(data)
        try:
            code, gap = self.collector.append(data)
        except (ValueError, TypeError, OverflowError):
            self.reset()
            raise
        if gap:
            self.batch = ()
            self.pending = None
            return dict(event="gap", resumed_ns=self.collector.last, physical_authority=False)
        if code is None:
            return None
        first = self.collector.begin
        item = self.reader.observe(code, first)
        output = guess(item)
        output.update(through_ns=self.collector.last, sha256=self.version)
        if self.observe_only or self.training:
            return output
        self.batch = (*self.batch, item)
        if len(self.batch) == CHUNK:
            info, asked = questions(self.batch, self.reader)
            key = secrets.token_hex(16)
            self.pending = (key, asked)
            output["question"] = dict(id=key, **info)
            self.batch = ()
        return output


class Classroom:
    """Build one immutable replacement in the background. Switch only after sync."""

    def __init__(self, stream: Stream, pool: ThreadPoolExecutor, send: Callable[[dict[str, Any]], None]):
        self.stream = stream
        self.pool = pool
        self.send = send
        self.lock = Lock()
        self.job: Future[None] | None = None

    def _learn(self, old: Choice, word: str) -> None:
        try:
            reader, record = self.stream.build(old, word)
            with self.lock:
                self.send(self.stream.install(old, word, reader, record))
        except BaseException:
            with self.lock:
                self.stream.failed = True
            raise

    def join(self) -> None:
        if self.job is not None:
            self.job.result()

    def accept(self, raw: bytes) -> None:
        if len(raw) > MAX_LINE:
            raise ValueError("oversize input")
        with self.lock:
            s = self.stream
            if s.failed or (not s.training and s.owner.current is not s.committed):
                raise RuntimeError("reopen the motion memory")
            try:
                data = decode(raw)
            except (ValueError, RecursionError):
                s.reset()
                self.send(dict(event="invalid", reason="invalid input", physical_authority=False))
                return
            try:
                if "reply" in data and data.get("word") is not None:
                    old = s.check_answer(data)
                    s.pending = None
                    s.training = True
                    self.job = self.pool.submit(self._learn, old, data["word"])
                    return
                output = s.accept(data)
            except ValueError as err:
                self.send(dict(event="invalid", reason=str(err)[:120], physical_authority=False))
                return
            if output is not None:
                self.send(output)


def demo() -> dict[str, Any]:
    from .motion_room import exercises, watch

    rows = []
    reader = Reader.build(foundation())
    for start_at in exercises(1):
        batch, q = watch(reader, 1, start_at)
        item = batch[q.slot]
        second = start_at + q.slot
        reference = prompt(1, second)[1]
        if not reference:
            raise ValueError("invalid practice")
        reader = reader.learned(item, reference)
        rows.append(
            dict(
                second=second + 1,
                before=item.outcome.label,
                teacher=reference,
                after=reader.forest.vote(item.code).label,
            )
        )
    body = packed(reader)
    if unpack(body) != reader:
        raise ArithmeticError("motion restart mismatch")
    return dict(
        event="demo",
        practice=True,
        person=1,
        lessons=rows,
        sha256=hashlib.sha256(body).hexdigest(),
        physical_authority=False,
    )


def emit(data: dict[str, Any]) -> None:
    print(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--store", type=Path, help="dedicated single-writer directory")
    mode.add_argument(
        "--demo", action="store_true", help="one public lesson sequence without creating a store"
    )
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--new", choices=("blank", "transfer"), help="initialize once in a new directory")
    init.add_argument(
        "--calibrate", type=Path, help="initialize with 4 x 3 seconds of personal reference readings"
    )
    parser.add_argument("--queued", action="store_true", help="bounded receive lane for paced input only")
    parser.add_argument("--watch", action="store_true", help="observe without queries or changes")
    args = parser.parse_args()
    if args.demo:
        if args.new or args.calibrate or args.watch or args.queued:
            parser.error("demo takes no other options")
        emit(demo())
        return 0
    try:
        if args.calibrate:
            with args.calibrate.open("rb") as raw:
                teacher = calibration(iter(lambda: raw.readline(MAX_LINE + 1), b""))
            start(args.store, Reader.build(teacher))
        elif args.new:
            start(args.store, Reader.build(foundation() if args.new == "transfer" else Teacher()))
        with journal(args.store) as owner:
            stream = Stream(owner, observe_only=args.watch)
            emit(dict(event="ready", observe_only=args.watch, **stream.receipt()))

            def consume(line: bytes) -> None:
                if len(line) > MAX_LINE:
                    raise ValueError("oversize input")
                try:
                    data = decode(line)
                except (ValueError, RecursionError):
                    stream.reset()
                    emit(dict(event="invalid", reason="invalid input", physical_authority=False))
                    return
                try:
                    output = stream.accept(data)
                except ValueError as err:
                    if stream.failed:
                        raise
                    emit(dict(event="invalid", reason=str(err)[:120], physical_authority=False))
                    return
                if output is not None:
                    emit(output)

            if args.queued:
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tfcd-motion") as pool:
                    room = Classroom(stream, pool, emit)
                    queued_lines(sys.stdin.fileno(), MAX_LINE, room.accept)
                    room.join()
            else:
                while line := sys.stdin.buffer.readline(MAX_LINE + 1):
                    consume(line)
    except (ValueError, RuntimeError, OSError, OverflowError, ArithmeticError, RecursionError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
