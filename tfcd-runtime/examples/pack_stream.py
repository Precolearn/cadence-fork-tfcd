"""Convert motion JSONL to TFCDI001. No disk access, no live actuator."""

from __future__ import annotations

import argparse
import sys
from typing import BinaryIO

from tfcd.dispatch import SelectiveEncoder
from tfcd.field_order import AnyOrderEncoder
from tfcd.imu import HEADER, Encoder
from tfcd.motion_stream import MAX_LINE

ENGINES = {"python": Encoder, "order": AnyOrderEncoder, "selective": SelectiveEncoder}


def convert(source: BinaryIO, sink: BinaryIO, encoder: Encoder) -> int:
    def send(data: bytes) -> None:
        if sink.write(data) != len(data):
            raise OSError("incomplete accelerometer write")
        sink.flush()

    send(HEADER)
    count = 0
    while row := source.readline(MAX_LINE + 1):
        if payload := encoder.encode(row):
            send(payload)
            count += 1
    if encoder.cut:
        raise ValueError("supply a frame after the segment marker")
    return count


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=ENGINES)
    args = p.parse_args()
    try:
        encoder = ENGINES[args.engine]()
        n = convert(sys.stdin.buffer, sys.stdout.buffer, encoder)
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"frames={n} bypassed={getattr(encoder, 'bypassed', 0)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
