"""Run every isolated equal-action voter intervention on the actual m7 clock."""

import argparse
import gzip
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from closed_alert_eval import FIELDS, ROOT, TRIALS, check_inputs, instrument
from fault_eval import demand, save
from negative_table_eval import build_driver
from single_fault_eval import mask
from switch_outage_eval import shifted

from tfcd.artifacts import digest, fixture

PLAN = "8bf8c6f766b8ada5aa50064b4c44ff235b5c718dcf7f63b17d87d68294fda8cf"
CODE = "d703b2e1a060154de5a714538b8df2d29e9afe543a4ec440697353480c78a388"
PARENT = "bd06c4cdab02f1985de315d8005ccfcf87e46e9c58f5d8f3c974c8097cb47686"
SOURCE = ROOT / "tools/mode_site.c"
PRIOR = ROOT / "research/evidence/closed-alert.json"
ARMS = "CERS"
CHANNELS = (*FIELDS, "again_mixed", "again_local", "replay_mode")
WIDTH = len(CHANNELS) * 85


def validate():
    check_inputs()
    demand(
        digest(ROOT / "research/MODE_SITE_PROTOCOL.md") == PLAN
        and digest(SOURCE) == CODE
        and digest(PRIOR) == PARENT,
        "protocol or input",
    )


def decode(raw):
    demand(len(raw) % WIDTH == 0, "row bytes")
    return np.unpackbits(np.frombuffer(raw, "u1"), bitorder="little").reshape(-1, 15, 680).view(bool)


def sites(row):
    return np.flatnonzero(row[1, :676] & row[10, :676] & row[11, :676] & (row[7, :676] == row[8, :676]))


def job(spec):
    exe, trial = spec
    p, i, move = trial
    models, x, y = shifted() if move else fixture()
    h = (i + 10) % 20
    body = b"".join(
        v.tobytes() for v in (models[i], x[i], y[i], x[h], fixture()[2][h], mask("delayed", p, i))
    )
    tape = subprocess.check_output([exe], input=body)
    data = decode(tape)
    demand(len(data) == 4 + len(sites(data[0])) + len(sites(data[1])), "intervention count")
    return tape


def run(folder, workers):
    validate()
    demand(1 <= workers <= 8 and len(TRIALS) == 81, "setup")
    folder.mkdir()
    path = folder / "sites.gz"
    stamp = hashlib.sha256()
    groups = []
    with (
        TemporaryDirectory() as tmp,
        path.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as g,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        exe = build_driver(Path(tmp), SOURCE, *instrument("m7"))
        for j, raw in enumerate(pool.map(job, [(exe, trial) for trial in TRIALS]), 1):
            groups.append(len(raw) // WIDTH)
            g.write(raw)
            stamp.update(raw)
            if j % 20 == 0 or j == 81:
                print(j, sum(groups), flush=True)
    save(
        folder / "sites.json",
        dict(
            schema="tfcd.mode-site-inputs.v1",
            protocol=PLAN,
            parent=PARENT,
            driver=CODE,
            order=list(ARMS),
            channels=list(CHANNELS),
            groups=groups,
            archive=digest(path),
            trace=stamp.hexdigest(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
