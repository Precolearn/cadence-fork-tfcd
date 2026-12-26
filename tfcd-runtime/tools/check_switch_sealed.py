"""Reissue all seven planes and reconstruct each closed interval at its upper binary64 value."""

import argparse
import gzip
import json
import math
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_context_lock import ROOT, check
from check_single_fault import base_mask
from check_switch_immediate import new_actor

from tfcd.artifacts import fixture

RECORD = struct.Struct("<Hdd595s")
COMMAND = struct.Struct("<Hdddd")


def compile_sealed(folder, fixed=None):
    library = new_actor(folder / "subject") if fixed is None else fixed
    raw = (ROOT / "tools/issued_outcome.c").read_text()
    start = raw.index("static void outcome(")
    with (folder / "issued_primitives.h").open("x") as file:
        file.write(raw[:start])
    exe = folder / "reissue"
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            *(["-DFIXED_WRITE_POLICY"] if fixed is not None else []),
            "-O3",
            "-fno-fast-math",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-static",
            "-I",
            str(ROOT / "native"),
            "-I",
            str(folder),
            "-I",
            str(ROOT / "tools"),
            str(ROOT / "tools/check_switch_range.c"),
            str(library.with_suffix(".a")),
            "-lm",
            "-ldl",
            "-pthread",
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


def compare(exe, p, i, truth, query, codes, expected):
    models, x, y = fixture()
    h = (i + 10) % 20
    pre = (
        models[i].tobytes()
        + x[i].tobytes()
        + np.asarray(truth, "<u8").tobytes()
        + x[h].tobytes()
        + y[h].tobytes()
    )
    check(np.array_equal(query, base_mask(p, i, True)), "schedule")
    check(len(codes) == len(expected) * COMMAND.size and len(expected) > 0, "intervals")
    request = pre + query.astype("u1").tobytes() + struct.pack("<I", len(expected)) + codes
    actual = subprocess.check_output([exe], input=request)
    check(actual == b"".join(expected), "sealed planes")
    return len(expected)


def nested(exe, idx, raw, truth=None):
    p, i = divmod(idx, 20)
    expected = []
    codes = bytearray()
    a, b = None, None
    for site, lo, end, record in RECORD.iter_unpack(raw):
        hi = math.nextafter(end, -math.inf)
        if not site:
            a, b = lo, hi
            left, right = 0.2, 1.0
        else:
            check(a is not None, "normal first")
            left, right = a, b
        codes.extend(COMMAND.pack(site, left, right, lo, hi))
        expected.append(record)
    return compare(
        exe, p, i, fixture()[2][i] if truth is None else truth, base_mask(p, i, True), codes, expected
    )


def run(folder, workers):
    check(1 <= workers <= 8, "workers")
    sizes = json.loads((folder / "segments.json").read_bytes())["late"]["records"]
    check(len(sizes) == 80, "families")
    with gzip.open(folder / "late.gz", "rb") as z:
        blocks = [z.read(RECORD.size * n) for n in sizes]
        check(not z.read(1), "tail")
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=workers) as pool:
        exe = compile_sealed(Path(tmp))
        total = 0
        for idx, n in enumerate(pool.map(nested, repeat(exe), range(80), blocks)):
            check(n == sizes[idx], "record count")
            total += n
            print(idx, n, total, flush=True)
    print("Verified", total, "delayed segments at the opposite endpoint.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.folder, args.workers)
