"""Reproduce the earlier time segments and draw fresh eight-session orderings."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from learned_correction_book import LOCK
from learned_correction_eval import FIELDS, ROOT, TEST, WIDTH, cohorts, fit, group

from tfcd.artifacts import digest

PLAN = "3a3ebf53fa0135c349d3a3ec41640acf3f996577f5c46ea62ae57339082a7780"
PREV = ROOT / "research/evidence/learned-correction.json"
PARENT = "8ba5523cf364c17623c3c06dd520657b749c9fbfe3804bd1985a0310b508d6d9"
PRIOR = ROOT / "research/evidence/learned-correction-prior.json"
STARTS = (*TEST, *(2027950101 + 100 * i for i in range(128)))
STREAMS = len(STARTS) * 4


def verify():
    demand(
        digest(ROOT / "research/PERSON_CHAIN_PROTOCOL.md") == PLAN
        and digest(PREV) == PARENT
        and digest(PRIOR) == LOCK
        and len(set(STARTS)) == 192,
        "pinned design",
    )


def capture(har, out):
    verify()
    pools = cohorts(har)
    demand(fit(pools) == json.loads(PRIOR.read_bytes()), "old split")
    out.mkdir()
    tape = out / "episodes.gz"
    trace = hashlib.sha256()
    original = json.loads(PREV.read_bytes())["ledger"]["tape"]["trace"]
    with tape.open("xb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z:
        for j, key in enumerate(STARTS):
            if j == 64:
                demand(trace.hexdigest() == original, "old sequences")
            for rows in group(pools, key, j, False):
                data = rows.tobytes()
                trace.update(data)
                z.write(data)
    save(
        out / "episodes.json",
        dict(
            schema="tfcd.person-chain-inputs.v1",
            protocol=PLAN,
            parent=PARENT,
            seeds=list(STARTS),
            trace=trace.hexdigest(),
            archive=digest(tape),
        ),
    )


def read(folder):
    verify()
    meta = json.loads((folder / "episodes.json").read_bytes())
    tape = folder / "episodes.gz"
    with gzip.open(tape, "rb") as handle:
        raw = handle.read(STREAMS * WIDTH + 1)
    demand(
        len(raw) == STREAMS * WIDTH
        and meta
        == dict(
            schema="tfcd.person-chain-inputs.v1",
            protocol=PLAN,
            parent=PARENT,
            seeds=list(STARTS),
            trace=hashlib.sha256(raw).hexdigest(),
            archive=digest(tape),
        ),
        "receipt",
    )
    prior = json.loads(PRIOR.read_bytes())
    data = np.frombuffer(raw, "u1").reshape(24, 8, 4, 680, len(FIELDS)).transpose(0, 2, 1, 3, 4)
    demand((data[:, :, :, :, 1].sum(-1) == 248).all() and (data[:, :, :, 676:, 1] == 0).all(), "schedule")
    return data, prior["counts"], meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("har", "out"):
        p.add_argument(name, type=Path)
    capture(**vars(p.parse_args()))
