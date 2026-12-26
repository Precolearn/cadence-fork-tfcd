"""Observe the same matched-action contract under different contextual ring allocations."""

import argparse
import gzip
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bank_count_build import layout
from context_lock_build import build
from fault_eval import demand, save
from impulse_limit_eval import DRIVER, PRIMITIVES, PROGRAM, ROOT, ROW, mask, probe

from tfcd.artifacts import digest, fixture

PLAN = "af3d7961ff3ba7b8f33dc9092203e019479d4c5c72961e92ff8bda243f7f2220"
PARENT = "c5ca36ad9741065eb2e061a0cab1e9d129363440d49697368619dc06ec194a3f"
STUDY = ROOT / "research/BANK_DELAY_PROTOCOL.md"
NAMES = ("A3x64", "A2x64", "A2x96", "F2x96", "L3x64", "L2x96")
PROGRAM_HASH = "23f160d49eca96042d5c604aa88daa845fe2bc3a7aab04059bd407d9991e1f52"


def runner(folder, name):
    src, ctl = layout(name)
    target = folder / name
    lib = build(target, src + probe("fastmid" if name.startswith("L") else "dual64"), ctl)
    prior = ROOT / "tools/issued_outcome.c"
    demand(
        digest(PROGRAM) == PROGRAM_HASH
        and digest(prior) == PRIMITIVES
        and digest(ROOT / "tools/single_fault.c") == DRIVER,
        "primitives",
    )
    base, tag, _ = prior.read_text().partition("static void outcome(")
    demand(tag and "static void apply(" in base, "header")
    with (target / "issued_primitives.h").open("x") as out:
        out.write(base)
    exe = target / "history"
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
            str(target),
            "-I",
            str(ROOT / "native"),
            "-I",
            str(ROOT / "tools"),
            str(PROGRAM),
            str(lib.with_suffix(".a")),
            "-lm",
            "-pthread",
            "-ldl",
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


def produce(folder, workers):
    demand(
        1 <= workers <= 8
        and digest(STUDY) == PLAN
        and digest(ROOT / "research/evidence/impulse-limit.json") == PARENT,
        "protocol",
    )
    models, x, y = fixture()
    samples = [p.tobytes() + b.tobytes() for p, b in zip(x, y, strict=True)]
    folder.mkdir(parents=True, exist_ok=False)
    trace = hashlib.sha256()
    groups = {}
    data = folder / "bank.gz"
    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        data.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as stream,
    ):
        for name in NAMES:
            exe = runner(folder, name)

            def process(job, exe=exe):
                phase, i = job
                payload = (
                    models[i].tobytes()
                    + samples[i]
                    + samples[(i + 10) % 20]
                    + mask("delayed", phase, i).tobytes()
                )
                return subprocess.check_output([exe], input=payload)

            for phase in range(4):
                sizes = []
                for blob in pool.map(process, [(phase, i) for i in range(20)]):
                    total = sum(b.bit_count() for b in blob[85:170])
                    demand(len(blob) == ROW * (1 + total) and 218 <= total <= 680, "record")
                    sizes.append(total)
                    trace.update(blob)
                    stream.write(blob)
                groups[f"{name}/{phase}"] = sizes
                print(name, phase, sum(sizes), flush=True)
    save(
        folder / "bank.json",
        dict(
            schema="tfcd.bank-tape.v1",
            protocol=PLAN,
            parent=PARENT,
            driver=digest(PROGRAM),
            trace=trace.hexdigest(),
            archive=digest(data),
            counts=groups,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    produce(a.output, a.workers)
