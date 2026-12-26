"""Replay actual-action rewards under four outcome assumptions and one negative control."""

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

PLAN = "6e2c5ea7d774840308fc9e898fb878c13cf9712b89d645e31b8d42759966a502"
PARENT = "a06e07895e64df51f4a9c5235d774f55d482ccbb8ddcac25f53dbb115143d0c2"
DRIVER = "1ab3327a9023a72d4ce2af8fecdc724b9eff38aa2cdc27275c93290c4b283324"
STUDY = ROOT / "research/ISSUED_OUTCOME_PROTOCOL.md"
RULES = ("matched", "atmost", "atleast", "unique", "copied")
PROGRAM = ROOT / "tools/issued_outcome.c"
BYTES = 7 * 85


def build(folder, name):
    library = compile_variant(folder, name)
    origin = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["source"][name]
    exe = folder / name / "outcome"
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


def parts(raw):
    cursor = 0
    for rule in RULES:
        total = sum(v.bit_count() for v in raw[cursor + 85 : cursor + 170])
        demand(218 <= total <= 680, "question count")
        end = cursor + (total + 1) * BYTES
        demand(end <= len(raw), "short history")
        yield rule, total, raw[cursor:end]
        cursor = end
    demand(cursor == len(raw), "extra history")


def produce(folder, workers):
    demand(1 <= workers <= 8 and digest(STUDY) == PLAN, "protocol")
    demand(
        digest(ROOT / "research/evidence/dispute-delay.json") == PARENT
        and digest(ROOT / "tools/single_fault.c") == DRIVER,
        "source",
    )
    models, x, y = fixture()
    rows = [a.tobytes() + b.tobytes() for a, b in zip(x, y, strict=True)]
    folder.mkdir(parents=True, exist_ok=False)
    stamp = hashlib.sha256()
    counts = []
    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        (folder / "issued.gz").open("xb") as output,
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
                return subprocess.check_output([exe], input=payload)

            for phase in range(4):
                for raw in pool.map(run, [(phase, i) for i in range(20)]):
                    sizes = [total for _, total, _ in parts(raw)]
                    stream.write(raw)
                    stamp.update(raw)
                    counts.append(sizes)
                print(
                    family,
                    phase,
                    len(counts),
                    sum(sum(v) for v in counts) + len(RULES) * len(counts),
                    flush=True,
                )
    demand(
        len(counts) == 160 and sum(r[3] for r in counts) == 18816 + 19936 and digest(STUDY) == PLAN,
        "unique path count",
    )
    save(
        folder / "issued.json",
        dict(
            schema="tfcd.issued-ledger.v1",
            protocol=PLAN,
            parent=PARENT,
            driver=DRIVER,
            program=digest(PROGRAM),
            counts=counts,
            trace=stamp.hexdigest(),
            archive=digest(folder / "issued.gz"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    produce(args.output, args.workers)
