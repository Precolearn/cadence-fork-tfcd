"""Build the local example from the first 1,024 seconds of MHEALTH subject 1."""

import argparse
import hashlib
import lzma
import struct
from pathlib import Path

SOURCE = "40adc79aeb08a9cc0f21c55347b0b2a01a4938232782fa3f39937e28d452fc40"


def extract(path):
    with lzma.open(path, "rb") as z:
        code = z.read(3225)
        body = z.read(3225 * 450 + 1)
    if (
        len(code) != 3225
        or max(code) > 7
        or len(body) != 3225 * 450
        or hashlib.sha256(body).hexdigest() != SOURCE
    ):
        raise ValueError("different source")
    return b"".join(
        struct.pack("<q18sH", i * 40_000_000, body[i * 18 : i * 18 + 18], 0) for i in range(25 * 1024)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("m1", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    data = extract(args.m1)
    if args.output:
        with args.output.open("xb") as stream:
            stream.write(data)
    elif data != (Path(__file__).resolve().parents[1] / "src/tfcd/data/listen.bin").read_bytes():
        raise ValueError("different packaged samples")
    print(len(data), hashlib.sha256(data).hexdigest())
