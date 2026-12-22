"""Read a frozen snapshot at 25 Hz. Never learn, authorize, or start an action here."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .field import read_frame
from .glimpse import DENSE, RANGE, Glimpse
from .ingest import queued_lines
from .journal import journal
from .motion_data import FILES, foundation
from .motion_stream import MAX_LINE, decode, emit, unpack
from .movement import CHANNELS, SECOND, quantize
from .scout import Reader


class Listener:
    def __init__(self, reader: Reader, *, dense: bool = False, changes: bool = False) -> None:
        self.kernel = Glimpse(reader)
        self.mode = DENSE if dense else RANGE
        self.changes = changes
        self.last = -1
        self.samples = np.zeros((SECOND, 3, 3), dtype=np.float64)
        self.first = 0
        self.index = 0
        self.previous: str | None = None
        self.accepted: str | None = None
        self.streak = 0
        self.count = 0

    def reset(self) -> None:
        self.index = 0
        self.streak = 0
        self.previous = None
        self.accepted = None

    def accept(self, data: dict[str, Any]) -> dict[str, Any] | None:
        try:
            stamp, values, gap = read_frame(data, CHANNELS, self.last)
        except (ValueError, TypeError, OverflowError):
            self.reset()
            raise
        if gap:
            self.reset()
        if self.index == 0:
            self.first = stamp
        self.samples[self.index] = values
        self.index += 1
        self.last = stamp
        if gap:
            return dict(event="gap", resumed_ns=stamp, physical_authority=False)
        if self.index < SECOND:
            return None
        self.index = 0
        self.count += 1
        x = quantize(self.samples)[None, ...]
        result = self.kernel.detail(x, self.mode)[0]
        word = self.kernel.words[int(result[0])] if result[0] >= 0 else None
        self.streak = self.streak + 1 if word == self.previous else 1
        self.previous = word
        if self.changes:
            if self.streak < 2 or self.accepted == word:
                return None
            self.accepted = word
        return dict(
            event="change" if self.changes else "observation",
            seconds=self.count,
            guess=word,
            from_ns=self.first,
            through_ns=self.last,
            consecutive=self.streak,
            trees=int(result[1]),
            tests=int(result[2]),
            roots=int(result[3]),
            measured=int(result[4]).bit_count(),
            physical_authority=False,
        )


def load(folder: Path | None, lab: bool) -> tuple[Reader, str, dict[str, str]]:
    if folder is None:
        return Reader.build(foundation()), FILES["motion.json"], {}
    with journal(folder) as owner:
        stamp = owner.current.digest
        if not lab:
            return unpack(owner.current.data), stamp, {}
        from .life import Mind
        from .motion_room import target
        from .workrooms import ROOMS

        mind = Mind.recover(owner)
        if not mind.motion:
            raise ValueError("the lab has no locally taught motion examples")
        book = mind.motion
        hints = {}
        if mind.workshop:
            for link in book.links:
                if target(mind.workshop, link, link.place):
                    page = mind.workshop.pages[link.place]
                    hints[link.word] = ROOMS[link.place] + " · " + page.names[link.goal]
        return book.reader, stamp, hints


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--store", type=Path, help="existing motion learner store")
    mode.add_argument(
        "--lab", type=Path, help="read an existing lab's public-demo words and optional reminders"
    )
    mode.add_argument(
        "--transfer", action="store_true", help="packaged movement bank, no personal calibration"
    )
    parser.add_argument(
        "--changes",
        action="store_true",
        help="report a new candidate only after two consecutive matching decisions",
    )
    parser.add_argument(
        "--dense", action="store_true", help="all measurements and votes instead of exact early exits"
    )
    parser.add_argument("--queued", action="store_true", help="bounded ingress for paced input only")
    a = parser.parse_args()
    try:
        reader, snapshot, hints = load(a.store or a.lab, bool(a.lab))
        engine = Listener(reader, dense=a.dense, changes=a.changes)
        emit(
            dict(
                event="ready",
                words=engine.kernel.words,
                snapshot=snapshot,
                changes=a.changes,
                physical_authority=False,
            )
        )

        def consume(line: bytes) -> None:
            if len(line) > MAX_LINE:
                raise ValueError("oversize input")
            try:
                row = engine.accept(decode(line))
            except (ValueError, RecursionError):
                engine.reset()
                emit(dict(event="invalid", physical_authority=False))
                return
            if row is not None:
                if row.get("guess", "") in hints:
                    row["reminder"] = hints[row["guess"]]
                emit(row)

        if a.queued:
            queued_lines(sys.stdin.fileno(), MAX_LINE, consume)
        else:
            while line := sys.stdin.buffer.readline(MAX_LINE + 1):
                consume(line)
    except (OSError, ValueError, RuntimeError, OverflowError, RecursionError) as e:
        parser.error(str(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
