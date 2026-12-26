"""Generate every reachable one- and two-ballot corruption on the native delayed controller."""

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

PLAN = "5622910f8d4bb401bdd0d1a580ee6499e20595eeb783c2b2a01a3f598145f946"
PARENT = "343262ff721d035f66321664af9d5f264ce028e6dfe56106e8eba2c3245de9a4"
PRIMITIVES = "51652547cab750a04359fd510630102b403f4e0c2566f7d03966d48db0a65dac"
DRIVER = "1ab3327a9023a72d4ce2af8fecdc724b9eff38aa2cdc27275c93290c4b283324"
STUDY = ROOT / "research/DOUBLE_RECEIPT_PROTOCOL.md"
PROGRAM = ROOT / "tools/double_receipt.c"
SIZE = 4 + 7 * 85


def build(folder):
    name = "native"
    library = compile_variant(folder, name)
    origin = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["source"][name]
    exe = folder / name / "double"
    src = ROOT / "tools/issued_outcome.c"
    demand(digest(src) == PRIMITIVES and digest(ROOT / "tools/single_fault.c") == DRIVER, "driver")
    before, marker, _ = src.read_text().partition("static void outcome(")
    demand(marker and "static void apply" in before, "receipt primitives")
    with (exe.parent / "issued_primitives.h").open("x") as header:
        header.write(before)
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
            "-I",
            str(exe.parent),
            "-I",
            str(ROOT / "tools"),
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
    folder.mkdir(parents=True, exist_ok=False)
    models, x, y = fixture()
    rows = [a.tobytes() + b.tobytes() for a, b in zip(x, y, strict=True)]
    exe = build(folder)
    groups = {}
    for category in ("singles", "pairs"):

        def generate(idx, category=category):
            phase, i = divmod(idx, 20)
            payload = (
                models[i].tobytes() + rows[i] + rows[(i + 10) % 20] + mask("delayed", phase, i).tobytes()
            )
            data = subprocess.check_output([exe, category], input=payload)
            count, rest = divmod(len(data), SIZE)
            demand(
                not rest
                and (
                    437 <= count <= 1361
                    if category == "singles"
                    else 218 * 217 // 2 <= count <= 680 * 679 // 2
                ),
                "record count",
            )
            return data

        trace = hashlib.sha256()
        counts = []
        archive = folder / (category + ".gz")
        with (
            archive.open("xb") as out,
            gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0, compresslevel=4) as pack,
            ThreadPoolExecutor(max_workers=workers) as jobs,
        ):
            # Only a bounded number of buffers may be live at once.
            for k in range(0, 80, workers):
                for data in jobs.map(generate, range(k, min(k + workers, 80))):
                    counts.append(len(data) // SIZE)
                    pack.write(data)
                    trace.update(data)
                    print(category, len(counts), counts[-1], sum(counts), out.tell(), flush=True)
        groups[category] = dict(counts=counts, archive=digest(archive), trace=trace.hexdigest())
        save(folder / (category + ".json"), groups[category])
    demand(digest(STUDY) == PLAN, "plan changed")
    save(
        folder / "double.json",
        dict(
            schema="tfcd.double-ledger.v1",
            protocol=PLAN,
            parent=PARENT,
            program=digest(PROGRAM),
            driver=DRIVER,
            primitives=PRIMITIVES,
            groups=groups,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    produce(args.output, args.workers)
