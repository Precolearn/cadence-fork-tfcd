"""Separate the cost of a probe, time to reply, and gating the action on that reply."""

import argparse
import gzip
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from context_lock_build import replace_one
from fault_eval import demand, save
from fork_forecast_eval import CUTS, ROOT, SOURCE, TRIALS, inputs, restrict
from negative_table_eval import build_driver
from single_fault_eval import mask

from tfcd.artifacts import digest, fixture

PLAN = "9afdc4051da32488c90191ddf1da17ab1846e9be336b6068b1a86b3ae7aea998"
LOCK = "7ea07aafe89198ba3b029b8e8a28c7c3823b87761ffe558be7aa157d3508fdc6"
PARENT = "d4c9d881c7343ddcdb0740c58aa4c6de3e252b1c681db960b5a19b0b2f25ad75"
ARMS = "ACQWFPOD"
WIDTH = 680 + 24 * 8 * 100
SETS = (271226, 281226)


def check():
    inputs()
    demand(
        digest(ROOT / "research/PROBE_WAIT_PROTOCOL.md") == PLAN
        and digest(ROOT / "research/evidence/fork-forecast-lock.json") == LOCK
        and digest(ROOT / "research/evidence/fork-forecast.json") == PARENT,
        "inputs",
    )


def instrument():
    s = replace_one(
        SOURCE.read_text(),
        "BASE, ONCE, TWENTY, ACTION_ONLY, QUERY_ONLY, ARMS",
        "BASE, NOW, ONLY, WAIT, FAILED, PASSIVE, ONCE, DOUBLE, ARMS",
    )
    a = s.index("            int take =")
    b = s.index("            paths[id][a][d] = tick", a)
    return (
        s[:a]
        + """            int inspect = a != NOW && a != BASE && a != PASSIVE;
            int forced = -1;
            if (inspect && !d && (plan[at] || copy.used + copy.pending_regular < CAP))
                forced = 1;
            int take = a == NOW && d < 20;
            if (d >= 5 && d < 25) {
                int bad = copy.log.asked[at] && !copy.log.reported[at];
                int another = 0;
                for (int t = at - 3; t < at; ++t)
                    another |= copy.log.asked[t] && !copy.log.reported[t];
                take |= a == WAIT || (bad && (a == FAILED || a == PASSIVE ||
                        (a == ONCE && d == 5) || (a == DOUBLE && another)));
            }
"""
        + s[b:]
    )


def setting(base, spec, data=None):
    p, i, name = spec
    models, x, _ = fixture() if data is None else data
    rng = np.random.default_rng([base, p, i])
    y = (x[i, :, 1] > x[i, :, 0]) ^ (rng.integers(100, size=680) == 0)
    r = rng.integers(24, size=680)
    for t in CUTS:
        if name == "step":
            y[t:] ^= True
        if name == "short":
            y[t : t + 12] ^= True
        if name == "gradual":
            y ^= np.arange(680) - t >= r
    s = np.random.default_rng([base + 1, p, i]).integers(30, size=16)
    positions = np.r_[96 + 30 * np.arange(16) + s, CUTS, CUTS + 12]
    return models[i], x[i], y.astype("<u8"), mask("delayed", p, i), positions.astype("<i4")


def run(task):
    exe, base, spec = task
    return subprocess.check_output([exe], input=b"".join(x.tobytes() for x in setting(base, spec)))


def generate(out, workers):
    check()
    demand(1 <= workers <= 8, "workers")
    out.mkdir()
    path = out / "probes.gz"
    trace = hashlib.sha256()
    with (
        TemporaryDirectory() as folder,
        path.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        directory = Path(folder)
        driver = directory / "probe.c"
        with driver.open("x") as handle:
            handle.write(instrument())
        exe = build_driver(directory, driver, *restrict("N"))
        for j, b in enumerate(pool.map(run, [(exe, k, t) for k in SETS for t in TRIALS]), 1):
            demand(len(b) == WIDTH, "shape")
            trace.update(b)
            z.write(b)
            if j % 80 == 0:
                print(j, flush=True)
    save(
        out / "probes.json",
        dict(
            schema="tfcd.probe-wait-raw.v1",
            protocol=PLAN,
            prior=LOCK,
            parent=PARENT,
            driver=hashlib.sha256(instrument().encode()).hexdigest(),
            trace=trace.hexdigest(),
            archive=digest(path),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    generate(**vars(parser.parse_args()))
