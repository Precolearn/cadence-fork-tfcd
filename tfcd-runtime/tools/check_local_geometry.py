"""Rebuild HAR with a circular storage array, a second native replay and insertion-order splits."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_context_lock import as_bits, bank, sample
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture
from tfcd.session import AuditSession

PRIOR = "624bc56ed3d30d7a4d73b39c1a698302758a7b805d8b105514330e9ff6eb7349"
PLAN = "abea59a898ff134cfa6d22a4ed2a10a78b8c719039b08aef60ad24807ebe226e"
SEEDS = (("real", 20000), ("repeat", 25122508), ("new1", 25123251), ("new2", 25123271))


def live(model, library, x, y):
    actor = AuditSession(model, library=library, guarded=True)
    a = []
    h = []
    good = None
    for t, (value, desired) in enumerate(zip(x, y, strict=True)):
        ns = 1000000 * t + 1
        step = actor.observe(value, good, release_ns=ns, entered_ns=ns, stamp_ns=ns + 10)
        require(not step.detached and step.tick == t, "invalid live observation")
        event = actor.update(replay=0)
        require((event is None) == (t == 0), "schedule")
        a.append(int(step.action))
        h.append(int.from_bytes(step.raw[80:88], "little"))
        good = bool(a[-1] == desired)
    require(set(h) <= {0, 1}, "fallback")
    return as_bits(h), as_bits(a)


def paths(total):
    values = [[] for _ in range(5)]
    for length_slot, neighbour_slot in product(range(5), repeat=2):
        if length_slot == neighbour_slot:
            continue
        node = 0
        other = iter((2, 3, 4))
        for step in range(5):
            variable = 0 if step == length_slot else 1 if step == neighbour_slot else next(other)
            target = node + (8, 4, 1, 1, 1)[variable]
            values[variable].append(int(total[target]) - int(total[node]))
            node = target
        require(node == 15, "insertion order")
    return [[sum(series), min(series), max(series)] for series in values]


def geometry(x, y, q, phases):
    n = len(x)
    points = np.concatenate((x, q))
    mult = 1 / np.sqrt(sum(column * column for column in points.T))
    unit = points * mult[:, None]
    times = np.arange(len(points)).clip(max=n)[:, None]
    ticks = np.arange(len(points))[:, None]
    ties = []
    actions = []
    stales = []
    for length in [24, 48]:
        # Pull the latest occupant of each physical slot, including a prefix shorter than the bank.
        slot = np.arange(length)
        owner = times - 1 - ((times - 1 - slot) % length)
        pos = np.maximum(owner, 0)
        gap = points[:, None] - points[pos]
        euclidean = sum(gap[:, :, j] ** 2 for j in range(4))
        angle = -sum(unit[:, j, None] * unit[pos, j] for j in range(4))
        for key in (euclidean, angle):
            key[owner < 0] = np.inf
        chronological = np.lexsort((-owner, angle), axis=1)
        plain = np.lexsort((-owner, euclidean), axis=1)
        storage = np.argsort(angle, axis=1, kind="stable")
        for k in [3, 5]:
            for key, order in [(angle, chronological), (euclidean, plain)]:
                same = key[ticks[:, 0], order[:, k - 1]] == key[ticks[:, 0], order[:, k]]
                ties.extend([int(same[60:n].sum()), int(same[n:].sum())])
            for mode, order in enumerate((storage, storage, chronological, plain)):
                local = order[:, :k]
                age = owner[ticks, local]
                selected = pos[ticks, local]
                cos = -angle[ticks, local]
                use = (age >= 0) & ((cos > 0.7) if mode < 2 else True)
                values = y[selected]
                if mode == 0:
                    w = np.where(use, (cos - 0.7) / 0.3, 0)
                    vote = (w * values).sum(1) > (w * (1 - values)).sum(1)
                else:
                    ones = (use & values.astype(bool)).sum(1)
                    zeros = use.sum(1) - ones
                    vote = ones > zeros
                    if mode > 1:
                        last = age.max(1)
                        vote[ones == zeros] = ((last >= 0) & (y[np.maximum(last, 0)] == 1))[ones == zeros]
                stale = use[:n] & (phases[selected[:n]] != phases[:, None])
                actions.append(vote)
                stales.append(stale.sum(1) > 0)
    return np.array(actions, dtype="u1"), np.array(stales, dtype="u1"), ties


def pack(rows):
    totals = list(map(sum, zip(*rows, strict=True)))
    a = [r[-1] - r[0] for r in rows]
    comparison = [sum(x > 0 for x in a), a.count(0), sum(x < 0 for x in a)]
    return dict(rows=rows, totals=totals, paths=paths(totals), comparison=comparison)


def panel(pool, raw, models, lib, seed, old, name, mode):
    n = 680
    t = np.arange(n)
    flip = mode == "reversing"
    phase = np.zeros(n, int)
    if flip:
        phase[160:300] = 1
        phase[420:560] = 1
    since = np.minimum.reduce([np.where(t >= v, t - v + 1, 1000) for v in (160, 300, 420, 560)])
    masks = [t >= 60]
    if flip:
        masks = [since <= 20, (since > 20) & (since <= 48), (since > 48) & (t >= 60)]
    counts = np.zeros((len(masks), 8, 6), int)
    totals = [[], []]
    ties = np.zeros(16, int)
    inputs, moves, rust = [hashlib.sha256() for i in range(3)]
    for i, model in enumerate(models):
        (x, truth), (q, z) = sample(pool, raw, i, True, draw=seed)
        y = truth.astype(int) ^ phase
        uid = hashlib.sha256(x.astype("<f8").tobytes() + q.astype("<f8").tobytes()).digest()
        inputs.update(uid)
        pred, flags, tie = geometry(x, y, q, phase)
        moves.update(pred.tobytes())
        moves.update(flags.tobytes())
        ties += np.array(tie)
        h, a = live(model, lib, x, y)
        require(h == as_bits(pred[0, :n]), "fallback prediction")
        rust.update(h.encode())
        rust.update(a.encode())
        if name in ("real", "repeat"):
            row = old[(name, mode, i)]
            require(
                row["truth"] == as_bits(y)
                and row["target"] == as_bits(z)
                and row["input_sha256"] == uid.hex(),
                "old record",
            )
            require(
                row["paths"]["native"]["local"] == h and row["paths"]["native"]["action"] == a,
                "old actions",
            )
            require(
                row["paths"]["knn48"] == dict(action=as_bits(pred[-1, :n]), hold=as_bits(pred[-1, n:])),
                "explicit reference",
            )
        hits = pred[:, :n] == y
        totals[0].append([int(v[60:].sum()) for v in hits])
        totals[1].append([int((v == z).sum()) for v in pred[:, n:]])
        for j, mask in enumerate(masks):
            for r in range(8):
                table = hits[r + 8].astype(int) - hits[r].astype(int)
                occasions = np.bincount((table + 1 + 3 * flags[r + 8])[mask], minlength=6)
                counts[j, r] += [
                    occasions[2] + occasions[5],
                    occasions[0] + occasions[3],
                    flags[r, mask].sum(dtype=int),
                    occasions[3:].sum(),
                    occasions[5],
                    occasions[3],
                ]
    return dict(
        stream=pack(totals[0]),
        hold=pack(totals[1]),
        inputs=inputs.hexdigest(),
        votes=moves.hexdigest(),
        native=rust.hexdigest(),
        ties=ties.tolist(),
        windows=[[int(mask.sum()) * 20, counts[j].tolist()] for j, mask in enumerate(masks)],
    )


def verify(har, folder, report):
    ref = ROOT / "research/evidence/capacity.json"
    require(sha(ref) == PRIOR and sha(ROOT / "research/LOCAL_GEOMETRY_PROTOCOL.md") == PLAN, "selection")
    par = json.loads(ref.read_bytes())
    ledger = folder / "events.jsonl"
    require(sha(ledger) == par["ledger"] and sha(har) == par["har"], "archives")
    old = {}
    for entry in ledger.read_text(encoding="ascii").splitlines():
        row = json.loads(entry)
        old[row["track"], row["world"], row["index"]] = row
    models, raw, _ = fixture()
    pool = bank(har)
    layouts = [[n, k, m] for n in [24, 48] for k in [3, 5] for m in range(4)]
    output = dict(
        schema="tfcd.local-geometry.v1",
        protocol=PLAN,
        prior=PRIOR,
        ledger=par["ledger"],
        har=par["har"],
        steps="NKWTR",
        layouts=layouts,
        seeds=dict(SEEDS),
        panels={},
    )
    reference = json.loads(report.read_bytes())
    with TemporaryDirectory() as cwd:
        lib = compile_variant(Path(cwd), "native")
        for name, seed in SEEDS:
            output["panels"][name] = {}
            for mode in ("fixed", "reversing"):
                observed = panel(pool, raw, models, lib, seed, old, name, mode)
                require(reference["panels"][name][mode] == observed, "wrong panel " + name + " " + mode)
                output["panels"][name][mode] = observed
                print(name, mode, "verified", flush=True)
    require(output == reference, "geometry")
    print("Verified 160 native trajectories, 3,481,600 votes and 20 attribution orders.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("har", "folder", "report"):
        p.add_argument(arg, type=Path)
    verify(**vars(p.parse_args()))
