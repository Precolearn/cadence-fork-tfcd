"""A causal 25 Hz learner. It asks for one label per ten clips and never controls hardware."""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import secrets
import struct
import sys
import weakref
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .artifacts import BIN, HOME, digest
from .certificates import Array
from .field import BATCH, CHANNELS, PER_WORD, Lexicon, encode, read_frame, word_ok
from .grounding import LENGTH, describe
from .journal import MAX_PAYLOAD, Journal, initialize, journal
from .lab import Lab
from .response import Listener

RATE = 25
SIZE = 36
PARTS = LENGTH // RATE
HEADER = struct.Struct("<8sI")
CLIPS = PER_WORD * PARTS
I16 = NDArray[np.int16]


@lru_cache(maxsize=1)
def _library() -> ct.CDLL:
    expected = ["libtfcd_pulse.so", "bin/tfcd_pulse.h"]
    if (BIN / "pulse.sha256").read_text("ascii").splitlines() != [
        f"{digest(HOME / n)}  {n}" for n in expected
    ]:
        raise ValueError("different short window kernel")
    lib = ct.CDLL(str((HOME / expected[0]).resolve(strict=True)))
    p = ct.c_void_p
    lib.tfcd_pulse_encode.argtypes = [p, p]
    lib.tfcd_pulse_encode.restype = ct.c_int
    lib.tfcd_pulse_open.argtypes = [p, ct.c_size_t, p, ct.c_size_t]
    lib.tfcd_pulse_open.restype = p
    lib.tfcd_pulse_drop.argtypes = [p]
    lib.tfcd_pulse_drop.restype = None
    lib.tfcd_pulse_search.argtypes = [p, p, ct.c_int, p]
    lib.tfcd_pulse_search.restype = ct.c_int
    return lib


def excerpt(x: Array) -> I16:
    raw = np.require(x, dtype=np.float64, requirements=["C", "A"])
    if raw.shape != (RATE, 3, 3):
        raise ValueError("need one complete second")
    v = np.empty(SIZE, dtype=np.int16)
    if _library().tfcd_pulse_encode(raw.ctypes.data, v.ctypes.data):
        raise ValueError("unrepresentable measurement")
    return v


class Memory:
    def __init__(self) -> None:
        self.book = Lexicon(CHANNELS)
        self.clips: dict[str, I16] = {}

    def teach(self, word: str, x: Array) -> str:
        if not word_ok(word) or x.shape != (125, 3, 3):
            raise ValueError("expected word and five seconds")
        codes = np.stack([excerpt(block) for block in x.reshape(PARTS, RATE, 3, 3)])
        if word in self.clips:
            codes = np.vstack((self.clips[word], codes))[-CLIPS:].copy()
        row = np.stack([encode(describe(x[:, k, :], native=True)) for k in range(3)])
        method = self.book.teach(word, row)
        self.clips[word] = codes
        return method

    def lengths(self) -> list[int]:
        return [min(PER_WORD, sum(q.count for q in g)) * PARTS for g in self.book.groups.values()]

    def pack(self) -> bytes:
        base = self.book.pack()
        if not self.book.lessons or tuple(self.clips) != self.book.names:
            raise ValueError("invalid word list")
        pieces = [HEADER.pack(b"PULSE001", len(base)), base]
        for v, n in zip(self.clips.values(), self.lengths(), strict=True):
            if v.shape != (n, SIZE) or v.dtype != np.int16 or v.min() < -1280 or v.max() > 1280:
                raise ValueError("bad short record")
            pieces.append(v.astype("<i2", copy=False).tobytes())
        payload = b"".join(pieces)
        if len(payload) + 32 > MAX_PAYLOAD:
            raise ValueError("pulse memory limit")
        return hashlib.sha256(payload).digest() + payload

    @classmethod
    def restore(cls, raw: bytes) -> Memory:
        payload = raw[32:]
        if not HEADER.size < len(payload) < MAX_PAYLOAD or hashlib.sha256(payload).digest() != raw[:32]:
            raise ValueError("damaged short record")
        magic, n = HEADER.unpack_from(payload)
        if magic != b"PULSE001" or not 0 < n < len(payload) - HEADER.size:
            raise ValueError("wrong pulse header")
        start = HEADER.size + n
        out = cls()
        out.book = Lexicon.restore(payload[HEADER.size : start])
        if out.book.channels != CHANNELS or len(payload) - start != 2 * SIZE * sum(out.lengths()):
            raise ValueError("inconsistent short record")
        for word, count in zip(out.book.names, out.lengths(), strict=True):
            out.clips[word] = (
                np.frombuffer(payload, dtype="<i2", count=count * SIZE, offset=start)
                .reshape(count, SIZE)
                .astype(np.int16)
            )
            start += count * SIZE * 2
        if out.pack() != raw:
            raise ValueError("noncanonical short record")
        return out

    @classmethod
    def load(cls, owner: Journal) -> Memory:
        receipt = owner.current
        memory = cls.restore(receipt.data) if receipt.data else cls()
        if receipt.tick != memory.book.lessons or receipt.reserved or receipt.generation != receipt.tick:
            raise ValueError("wrong lesson clock")
        return memory


class Search:
    """A read-only native copy of the codebook. The allocation is released with this object."""

    def __init__(self, memory: Memory):
        memory.pack()
        self.names = memory.book.names
        counts = np.array(memory.lengths(), dtype=np.uint8)
        matrix = np.ascontiguousarray(np.vstack(tuple(memory.clips.values())), dtype=np.int16)
        self.size = len(matrix)
        self.setup_pairs = (self.size**2 - sum(int(n) ** 2 for n in counts)) // 2
        self._lib = _library()
        self._bank = self._lib.tfcd_pulse_open(
            matrix.ctypes.data, self.size, counts.ctypes.data, len(counts)
        )
        if not self._bank:
            raise ValueError("invalid pulse dictionary")
        self._release = weakref.finalize(self, self._lib.tfcd_pulse_drop, self._bank)

    def find(self, vec: I16, hint: int = -1) -> tuple[int, int, int, bool]:
        if (
            vec.dtype != np.int16
            or vec.shape != (SIZE,)
            or type(hint) is not int
            or not -1 <= hint < len(self.names)
        ):
            raise ValueError("invalid short query")
        x = np.require(vec, requirements=["C", "A"])
        result = (ct.c_int32 * 4)()
        if self._lib.tfcd_pulse_search(self._bank, x.ctypes.data, hint, result):
            raise ValueError("bad pulse values")
        return int(result[0]), int(result[1]), int(result[2]), bool(result[3])


class Lesson:
    def __init__(self, owner: Journal):
        self.owner = owner
        self.memory = Memory.load(owner)
        self.previous = -1
        self.ticks = 0
        self.buffer = np.empty((BATCH, LENGTH, 3, 3))
        self.filled = self.complete = 0
        self.pending: tuple[str, int, Array] | None = None
        self.failed = False

    def accept(self, data: dict[str, Any]) -> dict[str, Any] | None:
        if self.failed:
            raise RuntimeError("failed write, reopen session")
        if isinstance(data, dict) and set(data) == {"word", "answer"}:
            if self.pending is None or data["answer"] != self.pending[0]:
                raise ValueError("stale request")
            _, i, chosen = self.pending
            self.failed = True
            method = self.memory.teach(data["word"], chosen)
            record = self.owner.publish(self.memory.book.lessons, self.memory.pack())
            self.pending = None
            self.failed = False
            return dict(
                event="taught",
                word=data["word"],
                clip=i,
                lessons=record.tick,
                sha256=record.digest,
                operation=method,
                physical_authority=False,
            )
        stamp, values, gap = read_frame(data, CHANNELS, self.previous)
        self.previous = stamp
        if gap:
            self.filled = self.complete = 0
            self.pending = None
        self.buffer[self.complete, self.filled] = values
        self.filled += 1
        if self.filled < LENGTH:
            return dict(event="gap", at_ns=stamp, physical_authority=False) if gap else None
        self.filled = 0
        self.complete += 1
        self.ticks += 1
        result: dict[str, Any] = dict(
            event="recorded", clip=self.ticks, at_ns=stamp, physical_authority=False
        )
        if self.complete == BATCH:
            features = np.stack([encode(describe(x[:, 0], native=True)) for x in self.buffer])
            selected = self.memory.book.select(features)
            n = self.ticks + 1 - BATCH + selected.index
            answer = secrets.token_hex(16)
            result["question"] = dict(
                token=answer, clip=n, gain=selected.gain, text=f"第 {n} 段的動作叫什麼？"
            )
            self.pending = (answer, n, self.buffer[selected.index].copy())
            self.complete = 0
        return result


class Confirmation:
    def __init__(self, swift: bool):
        self.swift = swift
        self.reset()

    def reset(self) -> None:
        self.previous = -1
        self.strong = False
        self.vote = self.latched = -1

    def accept(self, choice: int, confidence: int) -> tuple[int, int]:
        vote = (
            choice if self.swift or (self.previous == choice and (self.strong or confidence == 2)) else -1
        )
        stable = vote if vote == self.vote and vote != self.latched else -1
        if stable != -1:
            self.latched = stable
        self.previous = choice
        self.strong = confidence == 2
        self.vote = vote
        return vote, stable


class Receiver:
    def __init__(self, owner: Journal, *, swift: bool = False, full: bool = False):
        memory = Memory.load(owner)
        if not memory.book.lessons:
            raise ValueError("no soundings to classify")
        self.digest = owner.current.digest
        self.search = Search(memory)
        self.full = full
        self.confirm = Confirmation(swift)
        self.buffer = np.empty((RATE, 3, 3))
        self.filled = self.seconds = 0
        self.previous = -1

    def accept(self, data: dict[str, Any]) -> dict[str, Any] | None:
        stamp, values, gap = read_frame(data, CHANNELS, self.previous)
        self.previous = stamp
        if gap:
            self.confirm.reset()
            self.filled = 0
        self.buffer[self.filled] = values
        self.filled += 1
        if self.filled < RATE:
            return dict(event="gap", at_ns=stamp, physical_authority=False) if gap else None
        self.filled = 0
        self.seconds += 1
        code = excerpt(self.buffer)
        raw, quality, visited, early = self.search.find(code, -1 if self.full else self.confirm.previous)
        vote, stable = self.confirm.accept(raw, quality)

        def lookup(index: int) -> str | None:
            return self.search.names[index] if index >= 0 else None

        return dict(
            event="observation",
            clip=self.seconds,
            at_ns=stamp,
            sha256=self.digest,
            physical_authority=False,
            observed=lookup(raw),
            strength=quality,
            examined=visited,
            early=early,
            agreement=lookup(vote),
            stable=lookup(stable),
            hop_points=25,
            window_points=25,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("action", choices=("teach", "observe", "status"))
    parser.add_argument("--respond-in", type=Path, help="existing sandbox with named simulation paths")
    parser.add_argument("--max-cycles", type=int, default=16, choices=range(1, 129), metavar="N")
    parser.add_argument("--swift", action="store_true", help="accept two consecutive votes")
    parser.add_argument("--full", action="store_true", help="scan every example")
    parser.add_argument("--seed", type=int, default=200)
    args = parser.parse_args()
    if args.action != "observe" and (args.respond_in or args.swift or args.full):
        parser.error("response options require observe")
    if args.respond_in and args.respond_in.resolve() == args.store.resolve():
        parser.error("separate lab store required")
    if args.action == "teach" and not args.store.exists():
        args.store.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        initialize(args.store)
    with ExitStack() as stack:
        disk = stack.enter_context(journal(args.store))
        if args.action == "status":
            state = Memory.load(disk)
            print(
                json.dumps(
                    dict(
                        names=state.book.names,
                        lessons=state.book.lessons,
                        excerpts=sum(state.lengths()),
                        bytes=len(disk.current.data),
                        sha256=disk.current.digest,
                        physical_authority=False,
                    ),
                    ensure_ascii=False,
                )
            )
            return 0
        reader: Lesson | Receiver = (
            Lesson(disk) if args.action == "teach" else Receiver(disk, swift=args.swift, full=args.full)
        )
        listener = None
        if args.respond_in:
            lab = Lab(stack.enter_context(journal(args.respond_in)), args.seed)
            listener = Listener(lab, args.max_cycles)
        while line := sys.stdin.readline(4097):
            if len(line) > 4096:
                raise ValueError("line too long")
            item = reader.accept(json.loads(line))
            if item:
                if listener:
                    item["response"] = listener.feed(item)
                print(json.dumps(item, allow_nan=False, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
