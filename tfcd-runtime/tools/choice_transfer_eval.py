"""Offline transfer of a frozen decision table versus a frozen donor's answers."""

import argparse
import hashlib
import json
from collections import deque
from pathlib import Path

import hard_eval
import numpy as np
from capacity_build import compile_variant
from context_lock_build import ROOT
from context_lock_eval import run_knn
from disjoint_eval import banks, selection
from fault_eval import demand
from learning_eval import SWITCHES, advance
from vote_strength_eval import local_margin, read_decisions

from tfcd.artifacts import digest, fixture, write

PLAN = "913d957ff1a52dad04b9461c97acd12ae2fac117e69e1620803ae00abd2273fd"
PARENT = "d76ac1e1d17bc4accf3faa2f06a1a6f7eee3478ae1b90ad6581073aff21ad1d6"
NAMES = ("A", "H", "knn48", "knn64", "strong", "three", "plain", "group", "C", "M", "C3", "M3")
PHASES = ("post", "warm", "onset", "enter", "return")


def band(value):
    return min(value // 500000, 6)


def frontier(grid):
    """At a fixed last threshold retain only the lexicographically first best prefix."""
    prior = [(0, ())] * 8
    for row in grid:
        current = []
        gain = 0
        for col in range(8):
            if col:
                gain += int(row[col - 1])
            score, prefix = min(prior[: col + 1], key=lambda v: (-v[0], v[1]))
            current.append((score + gain, (*prefix, col - 1)))
        prior = current
    return list(min(prior, key=lambda v: (-v[0], v[1]))[1])


def fit(totals):
    return dict(plain=frontier(totals.sum(axis=0)), group=[frontier(layer) for layer in totals])


def tabulate(entries, totals):
    for y, a, h, _, _, u, v, d in entries[60:]:
        if a != h:
            totals[d + 3, band(u), band(v)] += 1 if a == y else -1


def decisions(entries, donor, matched, table):
    old = deque(maxlen=3)
    ctrl = deque(maxlen=3)
    for t, (entry, c, m) in enumerate(zip(entries, donor, matched, strict=True)):
        y, a, h, k48, k64, u, v, d = entry
        if t < 2:
            demand(a == h, "first answers forced")
            c = m = h
        i, j = band(u), band(v)
        plain = a if j <= table["plain"][i] else h
        grouped = a if j <= table["group"][d + 3][i] else h
        yield (
            a,
            h,
            k48,
            k64,
            a if u > v else h,
            a if d > 0 else h,
            plain,
            grouped,
            c,
            m,
            c if sum(old) > 0 else h,
            m if sum(ctrl) > 0 else h,
        )
        if t >= 2:
            old.append(int(c == y) - int(h == y))
            ctrl.append(int(m == y) - int(h == y))


def shifted(truth, bounds):
    y = truth.copy()
    for begin, end in (bounds[:2], bounds[2:]):
        y[begin:end] ^= 1
    return y


def batches(group, rep, i, side):
    (x, y, p), (q, z, owners) = group
    r = selection(y, rep, i, side)
    s = selection(z, rep, i, 1 - side)
    demand(not set(p[r]) & set(owners[s]), "overlap")
    return (x[r], y[r]), (q[s], z[s], owners[s])


def replay(lib, model, x, y, hold=None):
    left = run_knn(x, y, x[:0], 48)
    right = run_knn(x, y, x[:0] if hold is None else hold, 64)
    stamp, entries, session, last = read_decisions(
        lib, model, x, y, local_margin(x, y), (left["action"], right["action"])
    )
    frozen = None
    if hold is not None:
        choice = advance(session, x[0], last, 680, 0)
        saved = session.checkpoint()
        c = [session.recall(row, choice.context) for row in hold]
        demand(saved == session.checkpoint(), "mutated donor")
        frozen = (c, list(map(int, right["hold"])))
    return stamp, entries, frozen


def batch_counts(actions, labels, people, points):
    right = actions == labels[:, None]
    pos = np.arange(len(labels)) % 680
    early = (pos[:, None] >= points) & (pos[:, None] < points + 20)
    enter = early[:, ::2].any(axis=1)
    back = early[:, 1::2].any(axis=1)
    masks = dict(post=pos >= 60, warm=pos < 60, onset=enter | back, enter=enter, **{"return": back})

    def totals(take):
        return [int(take.sum()), *right[take].sum(axis=0).tolist()]

    phases = {name: totals(take) for name, take in masks.items()}
    demand([phases[k][0] for k in PHASES] == [37200, 3600, 4800, 2400, 2400], "counts")
    users = {str(int(p)): totals((people == p) & masks["post"]) for p in np.unique(people)}
    demand(
        len(users) == 15 and np.array_equal(np.sum(list(users.values()), axis=0), phases["post"]),
        "user totals",
    )
    comparisons = {}
    for candidate, base in (("group", "H"), ("group", "A"), ("C3", "H"), ("M3", "H")):
        v, w = NAMES.index(candidate), NAMES.index(base)
        changed = masks["post"] & (actions[:, v] != actions[:, w])
        win = int(right[changed, v].sum())
        loss = int(right[changed, w].sum())
        demand(
            win + loss == int(changed.sum())
            and win - loss == phases["post"][1 + v] - phases["post"][1 + w],
            "accounting",
        )
        comparisons[candidate + "-" + base] = [win, loss]
    h = dict(zip(NAMES, phases["post"][1:], strict=True))
    return dict(
        phases=phases,
        users=users,
        comparisons=comparisons,
        transfer=h["group"] >= max(h[k] for k in NAMES[:4]),
        frozen=h["C3"] >= max(h["H"], h["M3"]),
        beats_local=h["C3"] > h["H"],
    )


def direction(lib, model_bank, data, side):
    first, other = data[side], data[1 - side]
    xx, qq, _, _ = hard_eval.zscore(first[0], other[0])
    parts = ((xx, *first[1:]), (qq, *other[1:]))
    grid = np.zeros((7, 7, 7), dtype=np.int64)
    records = []
    source_hashes = []
    for rep in range(3):
        for i, model in enumerate(model_bank):
            (x, y), (q, z, who) = batches(parts, rep, i, side)
            fixed, a, frozen = replay(lib, model, x, y, q)
            flipped, b, _ = replay(lib, model, x, shifted(y, SWITCHES))
            tabulate(a, grid)
            tabulate(b, grid)
            source_hashes.append(
                hashlib.sha256(
                    bytes.fromhex(fixed + flipped) + bytes(frozen[0]) + bytes(frozen[1])
                ).hexdigest()
            )
            rng = np.random.default_rng([25122617, side, rep, i])
            cuts = np.array(SWITCHES) + rng.integers(-16, 17, 4)
            records.append((i, q, z, who, cuts, frozen))
    table = fit(grid)
    worlds = {}
    for world in ("fixed", "reversing"):
        predicted = []
        answers = []
        owners = []
        windows = []
        checks = []
        for i, x, y, p, cuts, frozen in records:
            truth = y if world == "fixed" else shifted(y, cuts)
            stamp, entries, _ = replay(lib, model_bank[i], x, truth)
            actions = np.asarray(list(decisions(entries, *frozen, table)), dtype=np.uint8)
            checks.append(
                hashlib.sha256(
                    bytes.fromhex(stamp)
                    + p.astype("u1").tobytes()
                    + cuts.astype("<u2").tobytes()
                    + actions.tobytes()
                ).hexdigest()
            )
            predicted.append(actions)
            answers.append(truth)
            owners.append(p)
            windows.append(np.tile(cuts, (680, 1)))
        stats = batch_counts(*[np.concatenate(v) for v in (predicted, answers, owners, windows)])
        worlds[world] = dict(traces=checks, **stats)
    return dict(table=table, sources=source_hashes, worlds=worlds)


def run(har, folder):
    evidence = ROOT / "research/evidence"
    demand(
        digest(ROOT / "research/CHOICE_TRANSFER_PROTOCOL.md") == PLAN
        and digest(evidence / "vote-strength.json") == PARENT,
        "lineage",
    )
    reference = json.loads((evidence / "capacity.json").read_bytes())
    demand(digest(har) == reference["har"], "data source")
    folder.mkdir(exist_ok=False)
    people = banks(har)
    models = fixture()[0]
    results = {}
    for arm in ("native", "dual64"):
        lib = compile_variant(folder, arm)
        demand(
            {k: digest(folder / arm / "src" / (k + ".rs")) for k in ("actor", "control")}
            == reference["source"][arm],
            "source identity",
        )
        for side in (0, 1):
            results[arm + "/" + str(side)] = direction(lib, models, people, side)
            print("Finished", arm, side, flush=True)
    return dict(
        schema="tfcd.choice-transfer.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        streams=960,
        ticks=652800,
        columns=["n", *NAMES],
        directions=results,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    data = run(args.har, args.directory)
    write(args.directory / "choice-transfer.json", data)
