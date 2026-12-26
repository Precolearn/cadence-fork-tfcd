"""Measure the immediate tradeoff and grade all one-conflict paths with delayed action receipts."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
import numpy as np
from check_context_lock import votes
from check_expiry import Host
from context_lock_build import build
from fault_eval import demand, save
from impulse_limit_eval import (
    ALTS,
    NAMES,
    PARENT,
    PLAN,
    PROGRAM,
    ROOT,
    ROW,
    STUDY,
    observer,
    probe,
    variant,
)
from issued_outcome_scores import split_bits
from live_context_eval import train_data
from live_proposal_scores import panel_input
from single_fault_scores import SWITCHES, recoveries

from tfcd.artifacts import digest, fixture

SEEDS = (20200, 2027012201, 2027012301, 2027012401)
HAR = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
STATS = (
    "paths",
    "answered",
    "asked",
    "kept",
    "held",
    "late_paths",
    "slips",
    "lost",
    "slow",
    "low",
    "interval",
    "high",
)
PAIR = ("both", "only_old", "only_new", "same", "improved", "regressed", "net", "actions", "held")
DIRECT = (
    "correct",
    "switched",
    "slow",
    "low",
    "interval",
    "high",
    "vs_prior",
    "altered",
    "first_band",
    "first_action",
)


def actual(lib, m, x, y, key, mark):
    host = Host(lib, m, x, y)
    z, h, ctx, bands = [], [], [], []
    last = None
    for t in range(681):
        mark.update(host.next(t, last, "timely"))
        f = host.frame
        if t:
            band = bands[-1]
            allowed = band > 0 if key == "native" else band in (1, 4) or (band == 3 and key in ALTS)
            demand(allowed == (ctx[-1] != f[5]), "activation")
        ctx.append(f[5])
        if t < 680:
            last = f[11]
            z.append(last)
            h.append(f[10])
            bands.append(lib.tfcd_conflict_band(host.addr[1], int(y[t] == last)))
    demand(max(bands) <= 4, "range")
    mark.update(hashlib.sha256(host.state()).digest())
    return np.asarray(z), np.asarray(h), np.asarray(ctx), np.asarray(bands)


def immediate(har):
    demand(digest(har) == HAR, "HAR")
    data = train_data(har)
    models, raw, _ = fixture()
    with TemporaryDirectory() as tmp:
        libs = {}
        for key in NAMES:
            src, control = variant(key)
            libs[key] = observer(build(Path(tmp) / key, src + probe(key), control))
        panels = {}
        for seed in SEEDS:
            for world, rev in hard.WORLDS:
                stamp = hashlib.sha256()
                rows = []
                for i, m in enumerate(models):
                    x, y, _ = panel_input(data, raw, "real", i, seed, rev)
                    comparators = [list(map(int, z)) for z, _ in votes(x, y, x[:0], lengths=(48, 64))]
                    row = [int(np.count_nonzero(y[60:] == c[60:])) for c in comparators]
                    original = {}
                    for key, lib in libs.items():
                        z, h, ctx, vals = actual(lib, m, x, y, key, stamp)
                        demand(np.array_equal(h, comparators[-1]), "fallback")
                        baseline = original.get(ALTS.get(key), (z, ctx, vals))
                        positions = np.flatnonzero(baseline[2] == 3) if key in ALTS else []
                        differences = np.flatnonzero(z != baseline[0])
                        if key in ALTS:
                            first = np.flatnonzero(ctx != baseline[1])
                            demand(
                                (len(first) == len(positions) == 0)
                                or (len(first) and len(positions) and first[0] == positions[0] + 1),
                                "first context difference",
                            )
                            demand(
                                not len(differences) or differences[0] >= first[0], "pre-shift mismatch"
                            )
                        original[key] = (z, ctx, vals)
                        score = int((z[60:] == y[60:]).sum())
                        row.append(
                            [
                                score,
                                int((np.diff(ctx) != 0).sum()),
                                *np.bincount(vals, minlength=5)[1:].tolist(),
                                score - int((baseline[0][60:] == y[60:]).sum()),
                                len(differences),
                                int(positions[0]) if len(positions) else -1,
                                int(differences[0]) if len(differences) else -1,
                            ]
                        )
                    rows.append(row)
                totals = np.sum([r[:3] for r in rows], axis=0).tolist()
                stats = {
                    key: np.sum([r[j + 3][:8] for r in rows], axis=0).tolist()
                    for j, key in enumerate(NAMES)
                }
                name = f"{seed}/{world}"
                panels[name] = dict(baselines=totals, methods=stats, trace=stamp.hexdigest(), rows=rows)
                print(name, totals, [t[0] for t in stats.values()], flush=True)
        return panels


def decode(blob):
    raw = np.unpackbits(np.frombuffer(blob, "u1"), bitorder="little").reshape(-1, 10, 680)
    paths = raw[:, :7].astype(bool)
    bands = raw[:, 7] + 2 * raw[:, 8] + 4 * raw[:, 9]
    demand(not (bands > 4).any() and not (bands[~paths[:, 3]] != 0).any(), "unpaid conflict")
    return paths, bands


def grade(blob, i, phase, y, held):
    paths, bands = decode(blob)
    sites = np.r_[-1, np.flatnonzero(paths[0, 1])]
    split_bits(paths, sites, phase, i, y, "matched")
    success = paths[:, 0] == y
    hold = (paths[:, 2] == held).sum(1)
    when = recoveries(success)
    late = (when == 0) | (when > 42)
    slips = []
    for j, t in enumerate(SWITCHES):
        part = success[:, t : t + 62]
        sums = np.pad(part.cumsum(1), ((0, 0), (1, 0)))
        weak = (sums[:, 20:] - sums[:, :-20]) < 19
        slips.append((weak & (when[:, j, None] > 0) & (np.arange(20, 63) > when[:, j, None])).any(1))
    dips = np.stack(slips, axis=1)
    lost = hold < hold[0]
    bad = late | dips
    totals = np.column_stack(
        [
            np.ones(len(sites), int),
            success.sum(1),
            paths[:, 1].sum(1),
            paths[:, 3].sum(1),
            hold,
            late.any(1),
            dips.sum(1),
            lost,
            *[(bands == b).sum(1) for b in range(1, 5)],
        ]
    )
    good = (~bad.any(1)) & ~lost
    worst = int(hold.argmin())
    severe = np.where(when == 0, 681, when).max(axis=1)
    first = int(np.argmax(~good)) if not good.all() else int(severe.argmax())
    sample = [
        int(sites[first]),
        *when[first].tolist(),
        *dips[first].astype(int).tolist(),
        int(hold[first]),
    ]
    summary = dict(
        clean=totals[0].tolist(),
        fault=totals[1:].sum(0).tolist(),
        robust=int((~late.any(0)).sum()),
        sustained=int((~bad.any(0)).sum()),
        slowest=int(when.max()),
        never=int((when == 0).sum()),
        loss=int(hold[0] - hold[worst]),
        low_site=int(sites[worst]),
        failed=int((~good).sum()),
        example=sample,
        early=when[0].tolist(),
        trace=hashlib.sha256(blob).hexdigest(),
    )
    return summary, (sites, good, success.sum(1), paths[:, 0], hold)


def pair(before, after):
    a, b = before[0], after[0]
    both, x, y = np.intersect1d(a, b, assume_unique=True, return_indices=True)
    demand(both[0] == -1, "clean pair")
    clean = int(after[2][0] - before[2][0])
    x, y = x[1:], y[1:]
    p, q = before[1][x], after[1][y]
    return [
        len(x),
        len(a) - 1 - len(x),
        len(b) - 1 - len(x),
        int((p == q).sum()),
        int((~p & q).sum()),
        int((p & ~q).sum()),
        int((after[2][y] - before[2][x]).sum()),
        int((before[3][x] != after[3][y]).sum()),
        int((after[4][y] - before[4][x]).sum()),
        clean,
    ]


def combine(rows):
    values = {k: np.sum([row[k] for row in rows], axis=0).tolist() for k in ("clean", "fault")}
    for f in ("robust", "sustained", "never", "failed"):
        values[f] = sum(r[f] for r in rows)
    for f in ("slowest", "loss"):
        values[f] = max(r[f] for r in rows)
    values["passed"] = values["failed"] == 0
    return dict(**values, rows=rows)


def ledger(folder):
    tape = json.loads((folder / "impulse.json").read_bytes())
    archive = folder / "impulse.gz"
    parent = ROOT / "research/evidence/issued-outcome.json"
    demand(digest(parent) == PARENT and digest(STUDY) == PLAN, "protocol")
    known = json.loads(parent.read_bytes())["panels"]
    _, x, y = fixture()
    target = np.roll(np.argmax(x[:, :, :2], axis=2), -10, axis=0)
    trace = hashlib.sha256()
    counts = {}
    panels = {}
    matchup = {}
    prior = {}
    with gzip.open(archive, "rb") as stream:
        for key in NAMES:
            for phase in range(4):
                name = f"{key}/{phase}"
                sizes = tape["counts"][name]
                demand(len(sizes) == 20 and all(218 <= n <= 680 for n in sizes), "sizes")
                counts[name] = sizes
                batch = []
                comparisons = []
                for i, n in enumerate(sizes):
                    raw = stream.read((n + 1) * ROW)
                    demand(len(raw) == (n + 1) * ROW, "short read")
                    trace.update(raw)
                    row, details = grade(raw, i, phase, y[i], target[i])
                    batch.append(row)
                    if key in ALTS:
                        comparisons.append(pair(prior.pop((ALTS[key], phase, i)), details))
                    elif key in ALTS.values():
                        prior[key, phase, i] = details
                if comparisons:
                    matchup[name] = np.sum(comparisons, axis=0).tolist()
                summary = combine(batch)
                if name in known:
                    old = known[name]["matched"]
                    for part in ("clean", "fault"):
                        demand(
                            summary[part][:8] == [old["totals"][part + "_" + k] for k in STATS[:8]],
                            "published totals",
                        )
                    for k in ("sustained", "robust", "slowest", "passed"):
                        demand(summary[k] == old[k], "published " + k)
                    demand(summary["loss"] == old["worst"], "published loss")
                panels[name] = summary
                print(name, summary["sustained"], summary["failed"], summary["loss"], flush=True)
        demand(not prior and not stream.read(1), "end")
    demand(
        tape
        == dict(
            schema="tfcd.impulse-tape.v1",
            protocol=PLAN,
            parent=PARENT,
            driver=digest(PROGRAM),
            trace=trace.hexdigest(),
            archive=digest(archive),
            counts=counts,
        ),
        "ledger",
    )
    return panels, matchup, tape


def score(har, folder):
    delayed, matched, tape = ledger(folder)
    full = immediate(har)
    gates = {}
    for name in NAMES:
        goals = [p["methods"][name][0] >= p["baselines"][0] for p in full.values()]
        phases = [delayed[f"{name}/{k}"]["passed"] for k in range(4)]
        gates[name] = [sum(goals), sum(phases), all(goals + phases)]
    return dict(
        schema="tfcd.impulse-limit.v1",
        protocol=PLAN,
        parent=PARENT,
        har=HAR,
        tape=tape,
        fields=list(STATS),
        direct=list(DIRECT),
        pairs=[*PAIR, "clean_net"],
        order=list(NAMES),
        delayed=delayed,
        matched=matched,
        full=full,
        gates=gates,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    opt = p.parse_args()
    save(opt.output, score(opt.har, opt.folder))
