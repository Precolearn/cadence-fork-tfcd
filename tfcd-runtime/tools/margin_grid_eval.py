"""Isolated two-ring controller builds with a predeclared margin by fast-value grid."""

import argparse
import gzip
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from bank_count_build import OBSERVE, layout
from bank_delay_eval import PROGRAM_HASH
from context_lock_build import build, replace_one
from fault_eval import demand, save
from impulse_limit_eval import DRIVER, PRIMITIVES, PROGRAM, ROOT, ROW, mask, probe

from tfcd.artifacts import digest, fixture

PLAN = "b04c8eeebb65a99e70125f9c2eb9825c04c4fb718edb6de19f5ab97da4e1c1a9"
BASE = "3e4b06310e0454cf39cd76829bbbccc82acbcbb8fd69427e1510edf2a5f0734d"
PRIOR = "8c0bbe1240a162d2718978769e6b736df107268828c38fba4825eab9da02489a"
STUDY = ROOT / "research/MARGIN_GRID_PROTOCOL.md"
MAIN = "6/101"
# Two known corners surround the primary. Names used in folders must be flat.
NAMES = ("6/101", "2/101", "10/110", "6/110", "2/110", "10/101", "4/101", "8/101", "4/110", "8/110")
CORNERS = {"2/101": "L2x96", "10/110": "A2x96"}


def source(key):
    demand(key in NAMES, "unknown grid entry")
    m, f = map(int, key.split("/"))
    code, ctl = layout("A2x96")
    code = replace_one(
        code,
        "if self.slow < 0.03 { 0.2 } else { 1.0 }",
        "if self.slow < 0.03 { 0.2 } else { " + str(m / 10) + " }",
    )
    code = replace_one(code, "self.fast >= 1.1", "self.fast >= " + str(f / 100))
    sensor = replace_one(probe("dual64"), "else {1.0}", "else {" + str(m / 10) + "}")
    return code, ctl, sensor


def make(folder, key, delayed, *, variant=source):
    code, ctl, sensor = variant(key)
    target = folder / key.replace("/", "_")
    lib = build(target, code + (sensor if delayed else OBSERVE), ctl)
    if not delayed:
        return lib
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


def collect(folder, workers, keys, variant):
    """Keep the clock, issue order and prior fixture identical across isolated variants."""
    demand(1 <= workers <= 8, "workers")
    models, x, y = fixture()
    data = [a.tobytes() + b.tobytes() for a, b in zip(x, y, strict=True)]
    folder.mkdir(parents=True, exist_ok=False)
    trace = hashlib.sha256()
    sizes = {}
    archive = folder / "grid.gz"
    with (
        TemporaryDirectory() as scratch,
        ThreadPoolExecutor(max_workers=workers) as pool,
        archive.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z,
    ):
        for key in keys:
            exe = make(Path(scratch), key, True, variant=variant)

            def process(job, exe=exe):
                phase, index = job
                payload = (
                    models[index].tobytes()
                    + data[index]
                    + data[(index + 10) % 20]
                    + mask("delayed", phase, index).tobytes()
                )
                return subprocess.check_output([exe], input=payload)

            for phase in range(4):
                lengths = []
                for raw in pool.map(process, [(phase, i) for i in range(20)]):
                    n = sum(b.bit_count() for b in raw[85:170])
                    demand(218 <= n <= 680 and len(raw) == ROW * (n + 1), "record")
                    lengths.append(n)
                    z.write(raw)
                    trace.update(raw)
                sizes[f"{key}/{phase}"] = lengths
                print(key, phase, sum(lengths), flush=True)
    return sizes, trace.hexdigest(), digest(archive)


def generate(folder, workers):
    demand(
        1 <= workers <= 8
        and digest(STUDY) == PLAN
        and digest(ROOT / "research/evidence/bank-count.json") == BASE,
        "plan",
    )
    counts, mark, archive = collect(folder, workers, NAMES, source)
    save(
        folder / "grid.json",
        dict(
            schema="tfcd.margin-tape.v1",
            protocol=PLAN,
            parent=PRIOR,
            driver=digest(PROGRAM),
            trace=mark,
            archive=archive,
            counts=counts,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    generate(a.output, a.workers)
