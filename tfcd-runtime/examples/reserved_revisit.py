"""Run a bounded simulator batch after durably reserving intervention ordinals on Linux."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import stat
import struct
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TextIO

from tfcd.intervention import Interventions, Tier

from .s2_revisit import Partition, Shadow, sample

LIMIT = 1 << 32
RECORD = struct.Struct(">8sQQ")
MAGIC = b"TFCD-K01"
DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def exclusive(root: Path) -> Iterator[int]:
    fd = os.open(root, DIRECTORY)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise PermissionError("use a private ledger directory with mode 0700")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


def write_ceiling(fd: int, ceiling: int) -> None:
    # A crash can consume extra ordinals. It must never make a released ordinal available again.
    record = RECORD.pack(MAGIC, ceiling, LIMIT - ceiling)
    temp = os.open("pending", os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=fd)
    try:
        if os.write(temp, record) != len(record):
            raise OSError("short budget write")
        os.fsync(temp)
    finally:
        os.close(temp)
    os.replace("pending", "ceiling", src_dir_fd=fd, dst_dir_fd=fd)
    os.fsync(fd)


def initialize(root: Path, floor: int = 0) -> None:
    if type(floor) is not int or not 0 <= floor < LIMIT:
        raise ValueError("invalid starting ordinal")
    root.mkdir(mode=0o700, parents=False, exist_ok=False)
    with exclusive(root) as fd:
        write_ceiling(fd, floor)
        parent = os.open(root.parent, DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)


def read_ceiling(fd: int) -> int:
    source = os.open("ceiling", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    try:
        st = os.fstat(source)
        if not (
            stat.S_ISREG(st.st_mode)
            and st.st_size == RECORD.size
            and st.st_nlink == 1
            and st.st_uid == os.geteuid()
            and stat.S_IMODE(st.st_mode) == 0o600
        ):
            raise ValueError("ledger metadata")
        body = os.read(source, RECORD.size + 1)
    finally:
        os.close(source)
    magic, spent, complement = RECORD.unpack(body)
    if magic != MAGIC or spent + complement != LIMIT:
        raise ValueError("invalid budget")
    return int(spent)


@contextmanager
def reserve(root: Path, frames: int, floor: int = 0) -> Iterator[tuple[int, int]]:
    """There can be at most one newly authorized first key per frame."""
    if type(frames) is not int or not 1 <= frames <= LIMIT or type(floor) is not int or floor < 0:
        raise ValueError("invalid budget request")
    with exclusive(root) as fd:
        base = read_ceiling(fd)
        last = base + frames
        if base < floor or last > LIMIT:
            raise ValueError("ordinal rollback or insufficient intervention horizon")
        write_ceiling(fd, last)
        yield base, last


def run(
    root: Path,
    frames: int,
    source: TextIO,
    output: TextIO,
    *,
    floor: int = 0,
    seed: int = 200,
    isolate: bool = False,
) -> None:
    with reserve(root, frames, floor) as (first, last):
        controller = Interventions(seed, spent=first)
        host = Partition() if isolate else Shadow()
        previous = first
        for row in range(frames):
            line = source.readline(8193)
            if not line:
                return
            if len(line) > 8192:
                raise ValueError("frame too long")
            x = sample(json.loads(line))
            event = controller.observe(x)
            current = event.authorized_pair_count
            if not previous <= current <= min(previous + 1, last):
                raise RuntimeError("ordinal outside the durable reservation")
            previous = current
            # Discard previous evidence on restart. Protect every 96-frame window across the boundary.
            if first and row < 95 and event.tier == Tier.MICRO:
                event = replace(event, tier=Tier.CALM)
            updated = host.observe(x, event)
            answer = {
                "physical_authority": False,
                "simulation_key": event.simulation_key,
                "tier": event.tier.name,
                "spent_pairs": current,
                "reserved_through": last,
                "updated": updated,
                "micro_writes": host.probes,
                "sustained_writes": host.sustained,
                "bank_switches": host.changes if isinstance(host, Partition) else 0,
            }
            print(json.dumps(answer, allow_nan=False), file=output, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--initialize", action="store_true", help="create a new ledger and exit")
    parser.add_argument(
        "--frames", type=int, default=1536, help="reserve and read at most this many frames"
    )
    parser.add_argument("--floor", type=int, default=0, help="externally retained minimum safe ordinal")
    parser.add_argument("--seed", type=int, choices=range(200, 220), default=200)
    parser.add_argument("--isolate", action="store_true")
    args = parser.parse_args()
    if args.initialize:
        initialize(args.directory, args.floor)
    else:
        run(
            args.directory,
            args.frames,
            sys.stdin,
            sys.stdout,
            floor=args.floor,
            seed=args.seed,
            isolate=args.isolate,
        )


if __name__ == "__main__":
    main()
