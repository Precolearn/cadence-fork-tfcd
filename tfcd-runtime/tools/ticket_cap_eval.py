"""Generate every possible first-split history under a finite query cap."""

import argparse
import gzip
import hashlib
import io
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from double_receipt_eval import build as primitives
from fault_eval import demand, save
from shifted_delay_eval import (
    BYTES,
    COUNT,
    HEADER,
    ROOT,
    cut_code,
    flips,
    mask,
    matches,
    positions,
    variants,
)

from tfcd.artifacts import digest, fixture

PLAN = "76aae1c07a4c6ff410009ba56c0a846f8b549dad5d21523892322a699ac48d7e"
PARENT = "16af9a46d7c1945914c3f95b4d88af5289f0b5b4d5aad7a4e720058a93df8a83"
PROGRAM_SHA = "66ebf7bd17e7d1c95aa42cbb267cdd69a00024ea7d1a6f02ee98d0d0915b4b65"
PROTOCOL = ROOT / "research/TICKET_CAP_PROTOCOL.md"
PROGRAM = ROOT / "tools/ticket_cap.c"


def verify_source():
    demand(digest(PROTOCOL) == PLAN and digest(PROGRAM) == PROGRAM_SHA, "scope")
    demand(digest(ROOT / "research/evidence/resolve-split.json") == PARENT, "parent")
    demand(
        digest(ROOT / "tools/shifted_delay_eval.py")
        == "d951eeeee559f38ccbcabff9e38c1310c1197c1378ef5d80f1bdaa114c6487e0",
        "cuts",
    )
    demand(
        digest(ROOT / "tools/double_receipt_eval.py")
        == "b05c4ec0966ce747aab6e9aac8598c5bd5154d6b91038019ee33bb2ff132b638",
        "primitives",
    )


def build(folder):
    root = primitives(folder).parent
    exe = root / "ticket-cap"
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-fno-fast-math",
            "-static",
            "-I",
            str(ROOT / "native"),
            "-I",
            str(root),
            "-I",
            str(ROOT / "tools"),
            str(PROGRAM),
            str(root / "target/release/libtfcd_s1.a"),
            "-lm",
            "-pthread",
            "-ldl",
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


def invoke(exe, left, right, labels):
    raw = subprocess.check_output([exe], input=left + labels.astype("<u8").tobytes() + right)
    n = sum(b.bit_count() for b in raw[85:170])
    demand(len(raw) == BYTES * (1 + n) and 217 <= n <= 232, "branches")
    return n, raw


def generate(folder, workers):
    demand(1 <= workers <= 8, "workers")
    verify_source()
    models, x, y = fixture()
    switches = flips(positions())
    packed = np.packbits(switches, axis=1, bitorder="little")
    base = np.argmax(x[:, :, :2], axis=2).astype("u1")
    demand(np.array_equal(base ^ switches[288], y), "canonical labels")
    folder.mkdir(parents=True, exist_ok=False)
    exe = build(folder)
    codes = cut_code(switches)

    def generate_family(task):
        phase, i = divmod(task, 20)
        left = models[i].tobytes() + x[i].tobytes()
        h = (i + 10) % 20
        right = x[h].tobytes() + y[h].tobytes() + mask("delayed", phase, i).tobytes()
        unseen = np.ones(COUNT, bool)
        groups = histories = expanded = 0
        output = io.BytesIO()
        stamp = hashlib.sha256()
        with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0, compresslevel=5) as tape:
            while unseen.any():
                k = int(unseen.argmax())
                n, raw = invoke(exe, left, right, base[i] ^ switches[k])
                same = matches(raw[:BYTES], k, packed)
                demand(same[k] and np.all(unseen[same]), "overlap")
                unseen[same] = False
                size = int(same.sum())
                header = HEADER.pack(task, k, n, size)
                sites = np.flatnonzero(np.unpackbits(np.frombuffer(raw[85:170], "u1"), bitorder="little"))

                def one(row, selected, sites=sites):
                    a = row - 1
                    labels = (base[i] ^ switches[selected]).astype("<u8")
                    return subprocess.check_output(
                        [exe, str(sites[a]), "0"], input=left + labels.tobytes() + right
                    )

                extra, m = variants(raw, np.flatnonzero(same), codes, one)
                for b in header, raw, extra:
                    tape.write(b)
                    stamp.update(b)
                groups += 1
                histories += 1 + n + m
                expanded += (1 + n) * size
        return output.getvalue(), [groups, histories, expanded, stamp.hexdigest()]

    archive = folder / "tickets.gz"
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool, archive.open("xb") as data:
        for task, (block, row) in enumerate(pool.map(generate_family, range(80))):
            data.write(block)
            rows.append(row)
            print(task, *row[:3], data.tell(), flush=True)
    demand(len(rows) == 80 and digest(PROTOCOL) == PLAN, "incomplete")
    save(
        folder / "tickets.json",
        dict(
            schema="tfcd.ticket-cap-history.v1",
            protocol=PLAN,
            parent=PARENT,
            driver=PROGRAM_SHA,
            archive=digest(archive),
            families=rows,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    arg = p.parse_args()
    generate(arg.output, arg.workers)
