"""Separate length, neighbour count and geometry on the original H and 48/5 endpoints."""

import argparse
import hashlib
import json
from itertools import permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
import numpy as np
from capacity_build import compile_variant
from context_lock_eval import digits, run_native
from fault_eval import demand
from validity_eval import ROOT

from tfcd.artifacts import digest, fixture, write

PLAN = "abea59a898ff134cfa6d22a4ed2a10a78b8c719039b08aef60ad24807ebe226e"
PRIOR = "624bc56ed3d30d7a4d73b39c1a698302758a7b805d8b105514330e9ff6eb7349"
SEEDS = {"real": 20000, "repeat": 25122508, "new1": 25123251, "new2": 25123271}
DIMS = tuple(product((24, 48), (3, 5), range(4)))
WORLDS = ("fixed", "reversing")
METHODS = "NKWTR"
CUTS = (160, 300, 420, 560)


def routes():
    paths = []
    for way in permutations(METHODS):
        if not way.index("W") < way.index("T") < way.index("R"):
            continue
        key = (24, 3, 0)
        steps = []
        for v in way:
            size, k, metric = key
            change = (
                (48, k, metric) if v == "N" else (size, 5, metric) if v == "K" else (size, k, metric + 1)
            )
            steps.append((METHODS.index(v), DIMS.index(key), DIMS.index(change)))
            key = change
        demand(key == DIMS[-1], "terminal vote")
        paths.append(steps)
    return paths


def margins(values):
    result = np.zeros((20, 5), dtype=int)
    for j, steps in enumerate(routes()):
        for m, left, right in steps:
            result[j, m] = int(values[right]) - int(values[left])
    demand(np.all(result.sum(1) == int(values[-1]) - int(values[0])), "loss accounting")
    return np.stack((result.sum(0), result.min(0), result.max(0)), axis=1).tolist()


def units(x):
    squared = (x * x).sum(1)
    demand(np.isfinite(squared).all() and np.all(squared >= 1.0e-28), "norm")
    return x * (1 / np.sqrt(squared))[:, None]


def bits(x, y, q, regime):
    length = len(x)
    data = np.vstack((x, q))
    normal = units(data)
    times = np.minimum(np.arange(len(data)), length)
    live = np.arange(len(data)) < length
    scopes = {}
    ties = []
    for size in (24, 48):
        pos = times[:, None] - 1 - np.arange(size)
        valid = pos >= 0
        safe = np.maximum(0, pos)
        cosine = np.where(valid, (normal[safe] * normal[:, None]).sum(2), -np.inf)
        dist = np.where(valid, ((data[safe] - data[:, None]) ** 2).sum(2), np.inf)
        ring = np.lexsort((safe % size, -cosine), axis=1)
        dot = np.argsort(-cosine, axis=1, kind="stable")
        near = np.argsort(dist, axis=1, kind="stable")
        rows = np.arange(len(data))[:, None]
        for k in (3, 5):
            for score, order in ((cosine, dot), (dist, near)):
                sides = score[rows, order[:, k - 1 : k + 1]]
                tie = sides[:, 0] == sides[:, 1]
                ties.extend((int(tie[60:length].sum()), int(tie[length:].sum())))
            for mode, ranking in enumerate((ring, ring, dot, near)):
                selected = ranking[:, :k]
                index = pos[rows, selected]
                ids = np.maximum(index, 0)
                sim = cosine[rows, selected]
                voter = (sim > 0.7) if mode < 2 else index >= 0
                power = np.maximum(0, sim - 0.7) / 0.3 if mode == 0 else voter.astype(float)
                net = ((2 * y[ids].astype(int) - 1) * power).sum(1)
                vote = net > 0
                if mode >= 2:
                    newest = index.max(1)
                    vote |= (net == 0) & (newest >= 0) & (y[np.maximum(newest, 0)] == 1)
                old = voter[live] & (regime[ids[live]] != regime[:, None])
                scopes[size, k, mode] = vote.astype("u1"), old.any(1)
    return np.stack([scopes[key][0] for key in DIMS]), np.stack([scopes[key][1] for key in DIMS]), ties


def relative(correct, stale):
    """One row for each (k,metric): score changes and old-rule exposure for 24 vs 48."""
    entries = []
    for i in range(8):
        old, new = correct[i], correct[i + 8]
        affected = stale[i + 8]
        gain = new & ~old
        loss = old & ~new
        entries.append(
            [int(a.sum()) for a in (gain, loss, stale[i], affected, gain & affected, loss & affected)]
        )
    return entries


def sections(reverse):
    times = np.arange(680)
    phase = np.zeros(680, int)
    region = np.full(680, 2, int)
    if reverse:
        for k in CUTS:
            phase[k:] ^= 1
            region[k : k + 20] = 0
            region[k + 20 : k + 48] = 1
    return phase, [(times >= 60) & (region == tag) for tag in ((0, 1, 2) if reverse else (2,))]


def summarize(records):
    rows = np.array(records, dtype=int)
    total = rows.sum(0)
    delta = rows[:, -1] - rows[:, 0]
    frequency = [int((np.sign(delta) == v).sum()) for v in (1, 0, -1)]
    return dict(rows=rows.tolist(), totals=total.tolist(), paths=margins(total), comparison=frequency)


def block(factory, library, models, archive, name, world):
    reverse = world == "reversing"
    phase, masks = sections(reverse)
    ledger = hashlib.sha256()
    features = hashlib.sha256()
    direct = hashlib.sha256()
    answer = []
    hold = []
    ties = []
    ages = []
    for i, model in enumerate(models):
        x, b, q, target = factory(i, SEEDS[name] + 200 + i)
        y = b.astype(int) ^ phase
        uid = hashlib.sha256(x.astype("<f8").tobytes() + q.astype("<f8").tobytes()).hexdigest()
        features.update(bytes.fromhex(uid))
        predictions, old, equal = bits(x, y, q, phase)
        # Rust emits the fallback before learning the current answer.
        native = run_native(model, library, x, y, q)
        demand(native["local"] == digits(predictions[0, :680]), "H mismatch")
        if name in ("real", "repeat"):
            known = archive[name, world, i]
            demand(
                known["input_sha256"] == uid
                and digits(y) == known["truth"]
                and digits(target) == known["target"],
                "old inputs",
            )
            demand(
                known["paths"]["native"]["local"] == native["local"]
                and known["paths"]["native"]["action"] == native["action"],
                "old Rust",
            )
            comparison = known["paths"]["knn48"]
            demand(
                comparison["action"] == digits(predictions[-1, :680])
                and comparison["hold"] == digits(predictions[-1, 680:]),
                "old 5NN",
            )
        right = predictions == np.r_[y, target]
        ledger.update(predictions.tobytes() + old.astype("u1").tobytes())
        direct.update((native["local"] + native["action"]).encode("ascii"))
        answer.append(right[:, 60:680].sum(1))
        hold.append(right[:, 680:].sum(1))
        ties.append(equal)
        ages.append([relative(right[:, :680][:, mask], old[:, mask]) for mask in masks])
    results = dict(
        stream=summarize(answer),
        hold=summarize(hold),
        ties=np.sum(ties, axis=0).tolist(),
        windows=[
            [int(mask.sum()) * 20, part]
            for mask, part in zip(masks, np.sum(ages, axis=0).tolist(), strict=True)
        ],
        inputs=features.hexdigest(),
        votes=ledger.hexdigest(),
        native=direct.hexdigest(),
    )
    for ix in range(8):
        net = sum(w[1][ix][0] - w[1][ix][1] for w in results["windows"])
        totals = results["stream"]["totals"]
        demand(net == totals[ix + 8] - totals[ix], "memory accounting")
    return results


def score(har, folder):
    source = ROOT / "research/evidence/capacity.json"
    demand(
        digest(ROOT / "research/LOCAL_GEOMETRY_PROTOCOL.md") == PLAN and digest(source) == PRIOR, "design"
    )
    prior = json.loads(source.read_bytes())
    entries = folder / "events.jsonl"
    demand(digest(entries) == prior["ledger"] and digest(har) == prior["har"], "inputs")
    data = {}
    with entries.open() as f:
        for line in f:
            row = json.loads(line)
            key = row["track"], row["world"], row["index"]
            demand(key not in data, "duplicate")
            data[key] = row
    a, b, _, c, d, _ = hard.load_har(har)
    bank = hard.real_bank(a, b, c, d)
    models, features, _ = fixture()

    def factory(index, seed):
        return hard.founder_pack("real", index, features, seed, {"real": bank}, False, None)[:4]

    outcomes = {}
    with TemporaryDirectory() as work:
        library = compile_variant(Path(work), "native")
        demand(
            {s: digest(Path(work) / "native/src" / (s + ".rs")) for s in ("actor", "control")}
            == prior["source"]["native"],
            "native source",
        )
        for name in SEEDS:
            group = {}
            for world in WORLDS:
                result = block(factory, library, models, data, name, world)
                group[world] = result
                print(
                    name, world, result["stream"]["totals"][::15], result["stream"]["paths"], flush=True
                )
            demand(group["fixed"]["inputs"] == group["reversing"]["inputs"], "draws")
            outcomes[name] = group
    return dict(
        schema="tfcd.local-geometry.v1",
        protocol=PLAN,
        prior=PRIOR,
        ledger=prior["ledger"],
        har=prior["har"],
        steps=METHODS,
        layouts=[list(t) for t in DIMS],
        seeds=SEEDS,
        panels=outcomes,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for item in ("har", "folder", "output"):
        cli.add_argument(item, type=Path)
    args = cli.parse_args()
    demand(not args.output.exists(), "existing report")
    write(args.output, score(args.har, args.folder))
