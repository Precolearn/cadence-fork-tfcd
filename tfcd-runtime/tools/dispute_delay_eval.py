"""Two checks at four steps, a third four steps later only when needed."""

import argparse
import gzip
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from capacity_build import compile_variant
from fault_eval import demand, save
from single_fault_eval import ROOT, mask

from tfcd.artifacts import digest, fixture

PLAN = "5424d6e017c408c447e847de11d718646a3fbf9e9f1b7a9a0bb9f68815229ee5"
PARENT = "74f45fb04158c522afea0ec58229a0a4c7cf465231141e898e2092e8b1d57a6a"
DRIVER = "1ab3327a9023a72d4ce2af8fecdc724b9eff38aa2cdc27275c93290c4b283324"
STUDY = ROOT / "research/DISPUTE_DELAY_PROTOCOL.md"
RULES = ("wait", "alert", "drop", "ignore")
PROGRAM = ROOT / "tools/dispute_delay.c"
BYTES = 680


def build(folder, name):
    library = compile_variant(folder, name)
    origin = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["source"][name]
    exe = folder / name / "dispute"
    for unit in ("actor", "control"):
        demand(digest(exe.parent / "src" / (unit + ".rs")) == origin[unit], "wrong controller")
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
            str(PROGRAM),
            str(library.with_suffix(".a")),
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
    demand(1 <= workers <= 8 and digest(STUDY) == PLAN, "plan")
    demand(
        digest(ROOT / "research/evidence/single-fault.json") == PARENT
        and digest(ROOT / "tools/single_fault.c") == DRIVER,
        "parent trace",
    )
    models, x, y = fixture()
    rows = [a.tobytes() + b.tobytes() for a, b in zip(x, y, strict=True)]
    folder.mkdir(parents=True, exist_ok=False)
    hashes = hashlib.sha256()
    size = 0
    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        (folder / "delayed.gz").open("xb") as output,
        gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as stream,
    ):
        for family in ("native", "dual64"):
            exe = build(folder, family)

            def run(job, exe=exe):
                phase, i = job
                payload = (
                    models[i].tobytes()
                    + rows[i]
                    + rows[(i + 10) % 20]
                    + mask("delayed", phase, i).tobytes()
                )
                raw = subprocess.check_output([exe], input=payload)
                n = sum(v.bit_count() for v in raw[85:170])
                demand(len(raw) == (1 + len(RULES) * n) * BYTES and 218 <= n <= 680, "trajectory count")
                return raw

            for phase in range(4):
                for raw in pool.map(run, [(phase, i) for i in range(20)]):
                    stream.write(raw)
                    hashes.update(raw)
                    size += len(raw) // BYTES
                print(family, phase, size, flush=True)
    demand(size == 160 + 4 * (18816 + 19936) and digest(STUDY) == PLAN, "original path count")
    save(
        folder / "dispute.json",
        dict(
            protocol=PLAN,
            parent=PARENT,
            driver=DRIVER,
            program=digest(PROGRAM),
            paths=size,
            trace=hashes.hexdigest(),
            archive=digest(folder / "delayed.gz"),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    produce(args.output, args.workers)
