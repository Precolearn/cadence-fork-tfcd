"""Collect frozen predictions and read-only controls on eight blocks of held-out returns."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import hard_eval as hard
import numpy as np
from capacity_build import compile_variant
from context_shift_eval import ARMS, WIDTH, R, sample
from fault_eval import demand
from window_identity_eval import parse

from tfcd.artifacts import digest, fixture, write

PLAN = "2902d8d7d114a7a96b2bae607dc9d66638fbe441cb4c52482549fff5b0115723"
PRIOR = "dc5223bd4b3b304dcee913f22d89bb2ecd75fbc4244f03779421be3927390f68"
COPIES = "e582c991fcf294c75677c2eec66138a55d079dbad44106667eead75b220b9308"
GROUPS = {"har": range(22, 38), "phone": range(38, 46), "watch": range(46, 54)}
SIZE = WIDTH + 480


def nearest(x, y, q):
    demand(x.shape == (48, 4) and y.shape == (48,), "48 samples")
    distance = np.sum((q[:, None] - x[None, ::-1]) ** 2, axis=2)
    picks = np.argsort(distance, axis=1, kind="stable")[:, :5]
    return (y[::-1][picks].sum(1) >= 3).astype("u1")


def datasets(har, wisdm):
    a, b, _, c, d, _ = hard.load_har(har)
    yield "har", hard.real_bank(a, b, c, d)
    for device, (rows, _) in parse(wisdm).items():
        x, y, person, keep = rows
        train = (person < 1630) & keep
        out = person >= 1630
        demand(np.all(keep[out]), "held out samples")
        source, target, mean, std = hard.zscore(x[train], x[out])
        yield device, (source, y[train], target, y[out], hard.ridge_fit(source, y[train]), mean, std)


def cases(name, bank):
    models, x, _ = fixture()
    weights = bank[4]
    for g in GROUPS[name]:
        for i, m in enumerate(models):
            past, labels, test, expected, *_ = hard.founder_pack(
                "real", i, x, 20000 * g + 200 + i, {"real": bank}, True, None
            )
            seen = past[:420].copy()
            seen[300:] = seen[300:, [2, 3, 0, 1]]
            before = labels[:420].astype(int)
            cut = int(np.random.default_rng([25122761, g, i]).integers(40, 78))
            q = test[:120]
            y = expected[:120].astype(int)
            shared = q @ weights[:-1] + weights[-1] > 0.5
            inf = np.asarray(
                [y, shared, nearest(seen[:48], before[:48], q), nearest(seen[-48:], before[-48:], q)],
                dtype="u1",
            )
            yield bytes((g, i, cut)) + inf.tobytes(), (m, seen, before, q, y, cut)


def capture(har, wisdm, folder):
    demand(
        digest(R / "FROZEN_ALARM_PROTOCOL.md") == PLAN
        and digest(R / "evidence/rank-repeat.json") == PRIOR
        and digest(R / "evidence/window-identity.json") == COPIES,
        "inputs",
    )
    folder.mkdir(parents=True, exist_ok=False)
    selection = dict(protocol=PLAN, har=digest(har), wisdm=digest(wisdm), prior=PRIOR, identity=COPIES)
    write(folder / "selection.json", selection)
    builds = json.loads((R / "evidence/capacity.json").read_bytes())["source"]
    libraries = {}
    for arm in ARMS:
        libraries[arm] = compile_variant(folder, arm)
        demand(
            {stem: digest(folder / arm / "src" / (stem + ".rs")) for stem in ("actor", "control")}
            == builds[arm],
            "library",
        )
    blocks = {}
    for name, bank in datasets(har, wisdm):
        wire = hashlib.sha256()
        signature = hashlib.sha256()
        count = 0
        with (
            (folder / (name + ".bin.gz")).open("xb") as f,
            gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as out,
        ):
            for arm in ARMS:
                for head, args in cases(name, bank):
                    chunk = head + sample(*args, libraries[arm], wire)
                    demand(len(chunk) == SIZE, "record")
                    out.write(chunk)
                    signature.update(chunk)
                    count += 1
                    if head[1] == 19:
                        print(name, arm, head[0], flush=True)
        demand(count == 40 * len(GROUPS[name]), "missing trial")
        blocks[name] = dict(paths=count * 6, wire=wire.hexdigest(), records=signature.hexdigest())
    demand(blocks.keys() == GROUPS.keys(), "panels")
    write(folder / "trace.json", dict(selection=selection, blocks=blocks))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "wisdm", "folder"):
        cli.add_argument(key, type=Path)
    capture(**vars(cli.parse_args()))
