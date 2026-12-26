"""Paired prefixes and independent forks on the delayed native replay clock."""

import argparse
import gzip
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from fault_eval import demand, save
from negative_table_eval import build_driver
from search_reward_eval import ROOT, check, restrict
from single_fault_eval import mask

from tfcd.artifacts import digest, fixture

PLAN = "fb13a8048ab0b1e56be5045bddbd6947b72dcf8ff1b96be13be40645959ce5e6"
CODE = "df276f6487377addd126697b13bfdc876e4bc852b90f32a41c4eaa70e8b22bf5"
SOURCE = ROOT / "tools/fork_forecast.c"
PARENT = "b87734ec2ab936d5574c4d48802018a68134507c7324db2fe107432bfc2b2f39"
ARMS = "AOCBD"
VERSIONS = "NT"
WORLDS = ("steady", "step", "short", "gradual")
SIZE = 680 + 24 * 5 * 100
CUTS = np.array([160, 300, 420, 560])
TRIALS = tuple((p, i, w) for p in range(4) for i in range(20) for w in WORLDS)


def inputs():
    check()
    demand(
        digest(ROOT / "research/FORK_FORECAST_PROTOCOL.md") == PLAN
        and digest(SOURCE) == CODE
        and digest(ROOT / "research/evidence/search-reward.json") == PARENT,
        "inputs",
    )


def anchors(phase, i):
    draw = np.random.default_rng([271227, phase, i]).integers(30, size=16)
    return np.r_[96 + np.arange(16) * 30 + draw, CUTS, CUTS + 12].astype("<i4")


def world(phase, i, name, x):
    rng = np.random.default_rng([271226, phase, i])
    y = np.argmax(x[:, :2], 1).astype("<u8") ^ (rng.integers(100, size=680) == 0)
    noise = rng.integers(24, size=680)
    demand(name in WORLDS, "world")
    for start in CUTS:
        if name == "step":
            y[start:] ^= 1
        if name == "short":
            y[start : start + 12] ^= 1
        if name == "gradual":
            y ^= noise < np.arange(680) + 1 - start
    return y


def generate_one(spec):
    exe, trial = spec
    phase, i, name = trial
    models, x, _ = fixture()
    payload = b"".join(
        a.tobytes()
        for a in (
            models[i],
            x[i],
            world(phase, i, name, x[i]),
            mask("delayed", phase, i),
            anchors(phase, i),
        )
    )
    data = subprocess.check_output([exe], input=payload)
    demand(len(data) == SIZE, "history width")
    return data


def generate(out, workers):
    inputs()
    demand(1 <= workers <= 8, "workers")
    out.mkdir()
    stamp = hashlib.sha256()
    archive = out / "forks.gz"
    with (
        TemporaryDirectory() as folder,
        archive.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for version in VERSIONS:
            root = Path(folder) / version
            root.mkdir()
            exe = build_driver(root, SOURCE, *restrict(version))
            for k, b in enumerate(pool.map(generate_one, [(exe, s) for s in TRIALS]), 1):
                z.write(b)
                stamp.update(b)
                if k % 40 == 0:
                    print(version, k, flush=True)
    save(
        out / "forks.json",
        dict(
            schema="tfcd.fork-forecast-raw.v1",
            protocol=PLAN,
            driver=CODE,
            parent=PARENT,
            trace=stamp.hexdigest(),
            archive=digest(archive),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    generate(**vars(p.parse_args()))
