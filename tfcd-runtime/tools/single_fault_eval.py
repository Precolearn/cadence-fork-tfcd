"""Enumerate every first wrong check on a clean founder path and rerun from empty state."""

import argparse
import gzip
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from audit_eval import FORMAL_DRAW, SEEDS, schedule
from capacity_build import compile_variant
from fault_eval import demand, save
from learning_eval import SWITCHES

from tfcd.artifacts import digest, fixture

ROOT = Path(__file__).resolve().parents[1]
PLAN = "71c26130e2c6497585eaa207b9fe9af1acb5c68c293cad8744214bdf1c1bf87f"
PROTOCOL = ROOT / "research/SINGLE_FAULT_PROTOCOL.md"
CASES = (("instant", "native", 21), ("delayed", "native", 4), ("delayed", "dual64", 4))


def mask(mode, rep, i):
    planned = np.zeros(680, dtype="u1")
    if mode == "instant":
        salt = FORMAL_DRAW + (8 * 10 + 16 if rep == 0 else 10000 + rep - 1)
        rng = np.random.default_rng([200 + i, SEEDS["sched"] + salt])
        planned[schedule(680, 8, rng)] = 1
    else:
        demand(mode == "delayed" and rep in range(4), "unknown mode or phase")
        planned[:64] = 1
        planned[rep::4] = 1
    demand(planned.sum() == (85 if mode == "instant" else 218), "plan coverage")
    return planned


def compile_replay(folder, name):
    lib = compile_variant(folder, name)
    exe = folder / name / "replay"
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
            str(ROOT / "tools/single_fault.c"),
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
    demand(digest(PROTOCOL) == PLAN and SWITCHES == (160, 300, 420, 560), "protocol")
    models, x, y = fixture()
    folder.mkdir(parents=True, exist_ok=False)
    programs = {name: compile_replay(folder, name) for name in ("native", "dual64")}
    samples = [a.tobytes() + b.tobytes() for a, b in zip(x, y, strict=True)]

    def run(job):
        mode, name, rep, i = job
        payload = models[i].tobytes() + samples[i] + samples[(i + 10) % 20] + mask(mode, rep, i).tobytes()
        return subprocess.check_output([programs[name], mode], input=payload)

    h = hashlib.sha256()
    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        (folder / "paths.bin.gz").open("xb") as dest,
        gzip.GzipFile(filename="", fileobj=dest, mode="wb", mtime=0, compresslevel=6) as archive,
    ):
        for mode, name, reps in CASES:
            for rep in range(reps):
                total = 0
                for blob in pool.map(run, ((mode, name, rep, i) for i in range(20))):
                    batch = np.unpackbits(np.frombuffer(blob, dtype="u1"), bitorder="little").reshape(
                        -1, 3, 680
                    )
                    demand(len(batch) == 1 + int(batch[0, 1].sum()), "branch count")
                    archive.write(blob)
                    h.update(blob)
                    total += len(batch) - 1
                print("Enumerated", mode, name, rep, total, flush=True)
    demand(digest(PROTOCOL) == PLAN, "changed rules")
    return h.hexdigest()


def evaluate(folder, workers):
    from single_fault_scores import score

    trace = produce(folder, workers)
    result = score(folder / "paths.bin.gz", CASES)
    demand(result["trace"] == trace and digest(PROTOCOL) == PLAN, "invalid ledger")
    save(folder / "single-fault.json", dict(protocol=PLAN, **result))
    print("Recovered on every path", {k: v["robust"] for k, v in result["groups"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    evaluate(args.folder.resolve(), args.workers)
