"""Single-writer POSIX store. Durable commit point is file sync + rename + directory sync."""

from __future__ import annotations

import fcntl
import hashlib
import os
import stat
import struct
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

HEADER = struct.Struct("<8sQQQ32sI")
MAGIC = b"TFCDJ001"
MAX_PAIRS = 1 << 32
MAX_RECORD = 256 * 1024
MAX_PAYLOAD = MAX_RECORD - HEADER.size - 32


@dataclass(frozen=True, slots=True)
class Record:
    generation: int
    reserved: int
    tick: int
    parent: bytes
    data: bytes

    def encode(self) -> bytes:
        if (
            not 0 <= self.generation < 2**64
            or not 0 <= self.reserved <= MAX_PAIRS
            or not 0 <= self.tick < 2**63
            or len(self.parent) != 32
            or len(self.data) > MAX_PAYLOAD
        ):
            raise ValueError("journal envelope")
        body = (
            HEADER.pack(MAGIC, self.generation, self.reserved, self.tick, self.parent, len(self.data))
            + self.data
        )
        return hashlib.sha256(body).digest() + body

    @property
    def digest(self) -> str:
        return self.encode()[:32].hex()

    @classmethod
    def decode(cls, raw: bytes) -> Record:
        if (
            not 32 + HEADER.size <= len(raw) <= MAX_RECORD
            or hashlib.sha256(raw[32:]).digest() != raw[:32]
        ):
            raise ValueError("journal integrity")
        tag, n, ceiling, tick, parent, length = HEADER.unpack_from(raw, 32)
        data = raw[32 + HEADER.size :]
        if tag != MAGIC or length != len(data):
            raise ValueError("unknown schema or length")
        result = cls(n, ceiling, tick, parent, data)
        if result.encode() != raw:
            raise ValueError("noncanonical state")
        return result


def _check(fd: int, *, directory: bool) -> None:
    meta = os.fstat(fd)
    if (
        meta.st_uid != os.geteuid()
        or meta.st_mode & 0o077
        or not (
            stat.S_ISDIR(meta.st_mode) if directory else stat.S_ISREG(meta.st_mode) and meta.st_nlink == 1
        )
    ):
        raise ValueError("private owned storage required")


def _read(fd: int) -> Record:
    handle = os.open("state", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    with os.fdopen(handle, "rb") as src:
        _check(handle, directory=False)
        return Record.decode(src.read(MAX_RECORD + 1))


def _write(fd: int, record: Record, hook: Callable[[str], None]) -> None:
    raw = record.encode()
    # Never open an abandoned temporary file for writing (it could be a link).
    with suppress(FileNotFoundError):
        os.unlink("next", dir_fd=fd)
    handle = os.open("next", os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=fd)
    with os.fdopen(handle, "wb", buffering=0) as out:
        split = len(raw) // 2
        for name, part in (("partial", raw[:split]), ("written", raw[split:])):
            if out.write(part) != len(part):
                raise OSError("short journal write")
            hook(name)
        os.fsync(handle)
        hook("file_sync")
    os.replace("next", "state", src_dir_fd=fd, dst_dir_fd=fd)
    hook("rename")
    os.fsync(fd)
    hook("directory_sync")


class Journal:
    """No automatic rollback. A corrupt/missing committed record always stops recovery."""

    def __init__(self, fd: int, current: Record):
        self._fd = fd
        self._owner = os.getpid()
        self._current = current
        self._busy = Lock()

    @property
    def current(self) -> Record:
        return self._current

    def _commit(self, item: Record, hook: Callable[[str], None]) -> Record:
        if self._owner != os.getpid() or not self._busy.acquire(blocking=False):
            raise RuntimeError("busy or inherited journal")
        try:
            if self._fd < 0 or item.parent != bytes.fromhex(self.current.digest):
                raise RuntimeError("closed or stale journal")
            fd, self._fd = self._fd, -1
            # After an ambiguous I/O failure only re-open can establish the commit point.
            _write(fd, item, hook)
            self._current = item
            self._fd = fd
            return item
        finally:
            self._busy.release()

    def publish(
        self, tick: int, data: bytes, *, reserve: int = 0, hook: Callable[[str], None] = lambda _: None
    ) -> Record:
        r = self.current
        if type(tick) is not int or tick <= r.tick or not isinstance(data, bytes) or not data:
            raise ValueError("new completed prefix required")
        if type(reserve) is not int or not 0 <= reserve <= MAX_PAIRS - r.reserved:
            raise ValueError("intervention horizon")
        return self._commit(
            Record(r.generation + 1, r.reserved + reserve, tick, bytes.fromhex(r.digest), data), hook
        )

    def reserve(self, frames: int, *, hook: Callable[[str], None] = lambda _: None) -> tuple[int, int]:
        r = self.current
        if type(frames) is not int or not 1 <= frames <= MAX_PAIRS - r.reserved:
            raise ValueError("intervention horizon")
        last = r.reserved + frames
        self._commit(Record(r.generation + 1, last, r.tick, bytes.fromhex(r.digest), r.data), hook)
        return r.reserved, last


def initialize(root: Path) -> None:
    """Create exactly once. Never infer a new life from a missing state file."""
    root.mkdir(mode=0o700)
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _check(fd, directory=True)
        _write(fd, Record(0, 0, 0, bytes(32), b""), lambda _: None)
        parent = os.open(root.parent, os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    finally:
        os.close(fd)


@contextmanager
def journal(root: Path, *, floor: int = 0, min_generation: int = 0) -> Iterator[Journal]:
    """Use externally retained floors to detect replacement of a whole store."""
    if any(type(v) is not int or v < 0 for v in (floor, min_generation)):
        raise ValueError("invalid journal floor")
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _check(fd, directory=True)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        r = _read(fd)
        if r.reserved < floor or r.generation < min_generation:
            raise ValueError("journal rollback")
        owner = Journal(fd, r)
        try:
            yield owner
        finally:
            owner._fd = -1
    finally:
        os.close(fd)
