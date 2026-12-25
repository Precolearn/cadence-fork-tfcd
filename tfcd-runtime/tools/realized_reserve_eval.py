"""Rebuild every fallback response, including the steps that never become a dispute."""

import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np
from choice_transfer_eval import batches
from disjoint_eval import banks
from fault_eval import demand
from hard_eval import zscore
from local_geometry_scores import units
from qualified_check_eval import ROOT, SHA, SOURCE, TRIALS, other, parse, split
from switch_direction_eval import histories

from tfcd.artifacts import digest, write

PLAN = "25b9976bb23e825ceb363c7a0cc984e5a6d92c846c25d4555838aa94035dcf37"
PARENT = "b9f347c18e6a7635a307486df885d53fc6657b967ee2e1ba3b737c742dea0738"
LOG = "51dcccd4b8168463828d0a3ca0f46ae0871d02513d296eeab341dee9cc44b118"


def neighborhood(x):
    v = units(x)
    t = np.arange(len(v))[:, None]
    pos = t - 1 - np.arange(24)
    ok = pos >= 0
    safe = np.maximum(0, pos)
    sim = np.where(ok, (v[safe] * v[:, None]).sum(2), -np.inf)
    order = np.lexsort((safe % 24, -sim), axis=1)[:, :3]
    index = safe[t, order]
    power = np.maximum(0, sim[t, order] - 0.7) / 0.3
    demand(((power == 0) | (index < t)).all(), "no current label")
    return index, power


def fallback(x, feedback):
    ix, w = neighborhood(x)
    signed = 2 * feedback[:, ix].astype(int) - 1
    return (signed * w).sum(axis=2) > 0


def samples(data, first):
    for side in range(2):
        donor, receiver = data[side], data[1 - side]
        a, b, _, _ = zscore(donor[0], receiver[0])
        groups = ((a, *donor[1:]), (b, *receiver[1:]))
        for rep in range(first, first + 24):
            for i in range(20):
                _, (x, y, owner) = batches(groups, rep, i, side)
                rng = np.random.default_rng([25122641, side, rep, i])
                c, d = int(rng.integers(160, 241)), int(rng.integers(420, 501))
                labels = [pair for init in (0, 1) for pair in histories(y, init, c, d)]
                true, reported = np.asarray(labels, dtype=np.uint8).transpose((1, 0, 2))
                yield x, owner, true, reported


def capture(har, wisdm, folder):
    root = ROOT / "research"
    demand(
        digest(har) == SOURCE
        and digest(wisdm) == SHA
        and digest(root / "REALIZED_RESERVE_PROTOCOL.md") == PLAN
        and digest(root / "evidence/owner-balance.json") == PARENT
        and digest(root / "evidence/qualified-check.json") == LOG,
        "sources",
    )
    folder.mkdir(parents=True, exist_ok=False)
    data = parse(wisdm)
    refs = {}
    for tag, (sensor, first, _, size) in TRIALS.items():
        print(tag, flush=True)
        inputs = banks(har) if sensor == "har" else (other if size == 21 else split)(data[sensor][0])
        vector = hashlib.sha256()
        stamp = hashlib.sha256()
        count = 0
        with (
            (folder / (tag + ".gz")).open("xb") as stream,
            gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0) as f,
        ):
            for x, who, y, shown in samples(inputs, first):
                demand(len(who) == 680 and who.min() > 0 and who.max() <= size, "people")
                vector.update(x.astype("<f8").tobytes())
                h = fallback(x, shown)
                code = (8 * who + 4 * y + 2 * shown + h).astype("u1").tobytes()
                stamp.update(code)
                f.write(code)
                count += len(code)
        demand(count == 2 * 24 * 20 * 8 * 680, "count")
        refs[tag] = dict(truth=stamp.hexdigest(), features=vector.hexdigest(), n=count)
    write(
        folder / "meta.json",
        dict(protocol=PLAN, parent=PARENT, log=LOG, har=SOURCE, wisdm=SHA, panels=refs),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("har", "wisdm", "folder"):
        p.add_argument(item, type=Path)
    capture(**vars(p.parse_args()))
