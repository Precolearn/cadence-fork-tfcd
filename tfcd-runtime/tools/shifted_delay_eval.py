"""Replay delayed decisions once per distinguishable family of four independent switches."""

import argparse
import gzip
import hashlib
import io
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from dispute_delay_eval import BYTES, DRIVER, PROGRAM, ROOT, RULES, build
from fault_eval import demand, save
from independent_cuts_eval import COUNT, flips, positions
from single_fault_eval import mask

from tfcd.artifacts import digest, fixture

PLAN = "2fdbbd8e51c3360f67e68b8e4546d0576388a9dfe01ef70ccccb2e8a645a8bd9"
PARENT = "a06e07895e64df51f4a9c5235d774f55d482ccbb8ddcac25f53dbb115143d0c2"
PROGRAM_SHA = "c61e35d4c9cff006cfcc0ed09d8a8e233466dd2118c22cc098b61cd94d8019ea"
PROTOCOL = ROOT / "research/SHIFTED_DELAY_PROTOCOL.md"
HEADER = struct.Struct("<HHHH")


def invoke(exe, left, right, labels):
    data = subprocess.check_output([exe], input=left + labels.astype("<u8").tobytes() + right)
    n = sum(v.bit_count() for v in data[85:170])
    demand(len(data) == BYTES * (1 + len(RULES) * n) and 218 <= n <= 680, "replay count")
    return n, data


def matches(raw, index, packed):
    # This includes all subsequent queries, even those added only by one fault.
    history = np.frombuffer(raw, "u1").reshape(-1, 8, 85)
    union = np.bitwise_or.reduce(history[:, 1])
    return np.all(((packed ^ packed[index]) & union) == 0, axis=1)


PATCH = struct.Struct("<HH")
COUNT_FIELD = struct.Struct("<I")
# Only the first seven positions of each eight-step interval vary.
VARIABLE = np.array([a + t for a in (160, 296, 416, 560) for t in range(7)])


def partial_program(exe):
    """Compile the identical pinned kernel with a harness that runs just one branch."""
    driver = PROGRAM.read_text()
    target = exe.with_name("single-dispute")
    mark = "    fault = -1;\n    dispute(WAIT);"
    demand(driver.count(mark) == 1, "C main")
    entry = driver.split(mark)[0].replace("int main(void)", "int main(int argc, char **argv)")
    tail = driver[driver.index("    release(&core);") :]
    text = (
        entry
        + """
    check(argc==3,"argument count");
    fault=atoi(argv[1]);
    int id=atoi(argv[2]);
    check(fault>=0 && fault<HISTORY && id>=0 && id<RULES,"fault branch");
    dispute((enum Rule)id);
"""
        + tail
    )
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
            str(ROOT / "tools"),
            "-x",
            "c",
            "-",
            "-x",
            "none",
            str(exe.parent / "target/release/libtfcd_s1.a"),
            "-lm",
            "-pthread",
            "-ldl",
            "-o",
            str(target),
        ],
        input=text.encode(),
        check=True,
    )
    return target


def cut_code(bits):
    return np.packbits(bits[:, VARIABLE], axis=1, bitorder="little").copy().view("<u4").ravel()


def query_codes(blob):
    q = np.frombuffer(blob, "u1").reshape(-1, 8, 85)[:, 1]
    return cut_code(np.unpackbits(q, axis=1, bitorder="little"))


def variants(raw, keys, codes, one):
    """Split a clean class again whenever one branch saw an extra distinguishing label."""
    active = query_codes(raw)
    diff = (codes[keys, None] ^ codes[keys[0]]) & active
    demand(not diff[:, 0].any(), "base class")
    found = []
    for row in np.flatnonzero(diff.any(0)):
        pending = diff[:, row] != 0
        while pending.any():
            k = int(keys[pending.argmax()])
            blob = one(int(row), k)
            demand(len(blob) == BYTES, "one replay")
            same = ((codes[keys] ^ codes[k]) & query_codes(blob)[0]) == 0
            demand(np.all(pending[same]) and same.any(), "branch overlap")
            pending[same] = False
            found.append(PATCH.pack(row, k) + blob)
    return COUNT_FIELD.pack(len(found)) + b"".join(found), len(found)


def generate(folder, workers):
    demand(1 <= workers <= 8 and digest(PROTOCOL) == PLAN, "plan and workers")
    demand(
        digest(PROGRAM) == PROGRAM_SHA and digest(ROOT / "tools/single_fault.c") == DRIVER, "C drivers"
    )
    demand(digest(ROOT / "research/evidence/dispute-delay.json") == PARENT, "canonical study")
    models, x, y = fixture()
    switches = flips(positions())
    packed = np.packbits(switches, axis=1, bitorder="little")
    base = np.argmax(x[:, :, :2], axis=2).astype("u1")
    demand(np.array_equal(base ^ switches[288], y), "canonical labels")
    folder.mkdir(parents=True, exist_ok=False)
    exe = build(folder, "native")
    narrow = partial_program(exe)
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
                    a, rule = divmod(row - 1, 4)
                    labels = (base[i] ^ switches[selected]).astype("<u8")
                    return subprocess.check_output(
                        [narrow, str(sites[a]), str(rule)], input=left + labels.tobytes() + right
                    )

                extra, m = variants(raw, np.flatnonzero(same), codes, one)
                for b in header, raw, extra:
                    tape.write(b)
                    stamp.update(b)
                groups += 1
                histories += 1 + len(RULES) * n + m
                expanded += (1 + len(RULES) * n) * size
        return output.getvalue(), [groups, histories, expanded, stamp.hexdigest()]

    archive = folder / "shifts.gz"
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool, archive.open("xb") as data:
        for task, (block, row) in enumerate(pool.map(generate_family, range(80))):
            data.write(block)
            rows.append(row)
            print(task, *row[:3], data.tell(), flush=True)
    demand(len(rows) == 80 and digest(PROTOCOL) == PLAN, "incomplete")
    save(
        folder / "shifts.json",
        dict(
            schema="tfcd.shifted-delay-history.v2",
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
