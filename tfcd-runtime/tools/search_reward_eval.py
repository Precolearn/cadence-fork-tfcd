"""Restrict when context search is eligible in an isolated diagnostic copy."""

import argparse
import gzip
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from closed_alert_eval import ARMS, BLOCK, CODE, FIELDS, ROOT, SOURCE, check_inputs, instrument
from context_lock_build import replace_one
from fault_eval import demand, save
from negative_table_eval import build_driver
from single_fault_eval import mask

from tfcd.artifacts import digest, fixture

PLAN = "06bdfc2efd08261794eba1cba8d1d3cb4ad0a29ae9ef9f5204f9d718576b439f"
PARENT = "bd06c4cdab02f1985de315d8005ccfcf87e46e9c58f5d8f3c974c8097cb47686"
MODES = "TNP"
COUNT = 242


def check():
    check_inputs()
    demand(
        digest(ROOT / "research/SEARCH_REWARD_PROTOCOL.md") == PLAN
        and digest(ROOT / "research/evidence/closed-alert.json") == PARENT,
        "inputs",
    )


def restrict(mode):
    actor, control = instrument("m7")
    if mode != "T":
        flag = {"N": "!reward", "P": "reward"}[mode]
        actor = replace_one(actor, "if wrong && (self.slow", f"if {flag} && wrong && (self.slow")
    return actor, control


def schedule(idx):
    demand(0 <= idx < COUNT, "index")
    p, i = divmod(idx, 20) if idx < 80 else (1, 17) if idx < 82 else divmod((idx - 82) % 80, 20)
    cuts = [160, 300, 420, 560]
    if idx >= 162:
        cuts = []
    elif idx >= 82:
        cuts = [v + 8 + (11 * i + 5 * p + 7 * k) % 17 for k, v in enumerate(cuts)]
    elif idx >= 80:
        cuts = [160, 296, 416, 560]
    return p, i, (8 if idx == 81 else -1), cuts


def data(idx):
    p, i, fault, cuts = schedule(idx)
    models, x, y = fixture()
    h = (i + 10) % 20
    target = np.argmax(x[[i, h], :, :2], 2)
    truth = target[0].astype("<u8")
    for start in cuts:
        truth[start:] ^= 1
    if idx < 80:
        demand(np.array_equal(truth, y[i]), "same baseline")
    return p, i, fault, cuts, truth, target, models, x, y[h]


def request(job):
    exe, idx = job
    phase, i, fault, _, truth, _, model, x, held = data(idx)
    body = b"".join(
        a.tobytes() for a in (model[i], x[i], truth, x[(i + 10) % 20], held, mask("delayed", phase, i))
    )
    tape = subprocess.check_output([exe, str(fault)], input=body)
    demand(len(tape) == BLOCK, "row")
    return tape


def generate(folder, workers):
    check()
    demand(1 <= workers <= 8, "workers")
    folder.mkdir()
    archive = folder / "routes.gz"
    trace = hashlib.sha256()
    with (
        TemporaryDirectory() as tmp,
        archive.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as tape,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for key in MODES:
            root = Path(tmp) / key
            root.mkdir()
            exe = build_driver(root, SOURCE, *restrict(key))
            for data in pool.map(request, [(exe, i) for i in range(COUNT)]):
                trace.update(data)
                tape.write(data)
            print(key, COUNT, flush=True)
    save(
        folder / "routes.json",
        dict(
            schema="tfcd.search-reward-raw.v1",
            protocol=PLAN,
            driver=CODE,
            parent=PARENT,
            archive=digest(archive),
            trace=trace.hexdigest(),
            keys=list(MODES),
            arms=list(ARMS),
            fields=list(FIELDS),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=2)
    generate(**vars(p.parse_args()))
