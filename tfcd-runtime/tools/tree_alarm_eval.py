"""Capture new trajectories for a fixed test of the order of binary receipts."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import hard_eval as hard
import numpy as np
from capacity_build import compile_variant
from context_shift_eval import ARMS, R, sample
from fault_eval import demand
from frozen_alarm_eval import datasets
from window_identity_eval import parse

from tfcd.artifacts import digest, fixture, write

PLAN = "ccfd12b2de26e38effec7a70675d20ee3aa9fa6a5d0f93eae7597a8064612dad"
PARENT = "c9e8041a2eeefc10a1c922558d52a84d2b476762c697aa205bc6d3f9a5d86378"
GROUPS = {"har": range(54, 70), "phone": range(70, 78), "watch": range(78, 86)}
WIDTH = 3 + 120 * (2 + 32 + 12)


def selection():
    prior = R / "evidence/frozen-alarm.json"
    demand(digest(R / "TREE_ALARM_PROTOCOL.md") == PLAN and digest(prior) == PARENT, "inputs")
    data = json.loads(prior.read_bytes())["trace"]["selection"]
    return dict(protocol=PLAN, prior=PARENT, har=data["har"], wisdm=data["wisdm"])


def cases(name, bank):
    models, x, _ = fixture()
    weights = bank[4]
    for g in GROUPS[name]:
        for i, model in enumerate(models):
            past, labels, test, truth, *_ = hard.founder_pack(
                "real", i, x, g * 20000 + 200 + i, {"real": bank}, True, None
            )
            seen = past[:420].copy()
            seen[300:] = seen[300:, [2, 3, 0, 1]]
            q = test[:120]
            y = truth[:120].astype("u1")
            shared = (q @ weights[:-1] + weights[-1] > 0.5).astype("u1")
            k = int(np.random.default_rng([25122761, g, i]).integers(40, 78))
            header = bytes((g, i, k)) + y.tobytes() + shared.tobytes() + q.astype("<f8").tobytes()
            yield header, (model, seen, labels[:420].astype(int), q, y, k)


def controls(wisdm):
    for name, ((x, y, p, keep), _) in parse(wisdm).items():
        scale = (p < 1630) & keep
        _, q, *_ = hard.zscore(x[scale], x)
        for who in range(1630, 1651):
            ids = np.flatnonzero((p == who) & keep)[:120]
            demand(len(ids) > 1, "no control")
            for order in ("original", "shuffled"):
                if order == "shuffled":
                    ids = np.random.default_rng([25122931, who]).permutation(ids)
                yield name, who, order, q[ids], y[ids].astype("u1")


def capture(har, wisdm, folder):
    refs = selection()
    demand(refs["har"] == digest(har) and refs["wisdm"] == digest(wisdm), "archives")
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "selection.json", refs)
    builds = json.loads((R / "evidence/capacity.json").read_bytes())["source"]
    libs = {}
    for arm in ARMS:
        libs[arm] = compile_variant(folder, arm)
        demand(
            {stem: digest(folder / arm / "src" / (stem + ".rs")) for stem in ("actor", "control")}
            == builds[arm],
            "variant",
        )
    blocks = {}
    for name, bank in datasets(har, wisdm):
        wire = hashlib.sha256()
        records = hashlib.sha256()
        paths = 0
        with (
            (folder / (name + ".bin.gz")).open("xb") as f,
            gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as out,
        ):
            for arm in ARMS:
                for header, args in cases(name, bank):
                    row = header + sample(*args, libs[arm], wire)[-1440:]
                    demand(len(row) == WIDTH, "record")
                    records.update(row)
                    out.write(row)
                    paths += 6
                    if header[1] == 19:
                        print(name, arm, header[0], flush=True)
        demand(paths == len(GROUPS[name]) * 240, "missing group")
        blocks[name] = dict(paths=paths, wire=wire.hexdigest(), records=records.hexdigest())
    demand(blocks.keys() == GROUPS.keys(), "cohorts")
    write(folder / "trace.json", dict(selection=refs, blocks=blocks))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "wisdm", "folder"):
        cli.add_argument(key, type=Path)
    capture(**vars(cli.parse_args()))
