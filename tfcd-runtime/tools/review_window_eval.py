"""Recheck negative reports and a fixed number of following audits under one raw error."""

import argparse
import gzip
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fault_eval import demand
from single_fault_eval import ROOT, compile_replay, mask
from single_fault_scores import records

from tfcd.artifacts import digest, fixture, write

PLAN = "139043a1047aaf62b1a0c0df8451fb4c06d96f6f898a4c8ce8faaf304cc5eaac"
SOURCE = "d973a718805acd4af469ddad51ff07a2e9ea2d45e7c44381499f8e4ab3b6af55"
OLD = "be5837078e3d2e861bc468cf73a29821c4b9089ec8517bc967b3562f351299c9"
GROUPS = {"existing": 21, "fresh": 10, "shifted": 10, "phase": 8, "gaps": 2}
SIZES = ("none", "0", "1", "2", "3", "4", "8", "16", "all")
NAMES = ("extra", "late", "hold", "either", "at_risk")
CUTS = (160, 300, 420, 560)


GAP_PLAN = "6adf1bc5c8dd3296583c3367edcf5f0346638f10c14bed7fe5d0fb24cfe68e52"
GAP_PARENT = "369e61ee95e0665face90f077ee28f006520831d6edccc850ca90d93ade01121"
PAIRS = {"pair": 64, "fixed": 8}


def offset_plan(group, r):
    cuts = np.array([161, 297, 417, 561])
    block = np.arange(0, 680, 8)
    if group == "pair":
        b, c = divmod(r, 8)
        block[cuts // 8 + 1] += b
        block[cuts // 8 + 2] += c
    else:
        demand(group == "fixed", "phase")
        block += r
    plan = np.zeros(680, dtype="u1")
    plan[block] = 1
    return cuts, plan


def witness(correct, kept, cuts, idx, lag, site, plan):
    schedule = np.flatnonzero(plan)
    left = schedule[schedule < site]
    right = schedule[schedule > site]

    def times(values):
        score = values.cumsum()
        out = []
        for c in cuts:
            start = np.arange(c, c + 23)
            valid = score[start + 19] - score[start - 1] >= 19
            out.append(20 + int(valid.argmax()) if valid.any() else 0)
        return out

    return dict(
        at=int(site),
        lag=int(lag) if lag < 1000 else None,
        previous=int(left[-1]) if len(left) else None,
        following=int(right[0]) if len(right) else None,
        reference=times(correct[0]),
        fault=times(correct[idx]),
        held=[int(kept[0]), int(kept[idx])],
    )


def settings(group, r, i):
    cuts = np.array(CUTS)
    if group == "existing":
        return cuts, mask("instant", r, i)
    blocks = np.arange(85)
    if group in ("fresh", "shifted"):
        offsets = np.random.default_rng([25122571, r, i]).integers(0, 8, 85)
        if group == "shifted":
            cuts += np.random.default_rng([25122572, r, i]).integers(-20, 21, 4)
    elif group == "phase":
        offsets = r
    elif group == "gaps":
        offsets = 7 * ((blocks + r) % 2)
    else:
        raise ValueError(group)
    plan = np.zeros(680, dtype="u1")
    plan[8 * blocks + offsets] = 1
    demand(plan.sum() == 85 and np.diff(cuts).min() >= 80, "invalid challenge")
    return cuts, plan


def timely(right, cuts):
    totals = np.cumsum(right, axis=1)
    start = cuts[:, None] + np.arange(23)
    return (totals[:, start + 19] - totals[:, start - 1] >= 19).any(axis=2)


def history(correct):
    order = np.arange(len(correct))
    last = np.maximum.accumulate(np.where(correct, -1000, order))
    return order - np.r_[-1000, last[:-1]]


def protect(ok, prior, size):
    if size == "none":
        return np.zeros(len(ok), bool)
    if size == "all":
        return np.ones(len(ok), bool)
    return (~ok) | (prior <= int(size))


def extremum(queries, correct, sites, guard, rescued):
    clean = len(sites) + int(guard.sum())
    # A bad second ballot costs one additional tie-breaker.
    worst = clean + int(guard.any())
    fees = np.full(len(sites), clean + 2, dtype=int) - guard
    # An unchecked first error is a different path. Compute all costs on that path.
    exposed = ~rescued
    if exposed.any():
        q = queries[1:][exposed].astype(bool)
        reported = correct[1:][exposed].copy()
        reported[np.arange(len(q)), sites[exposed]] ^= True
        rank = q.cumsum(axis=1, dtype=np.int16)
        last = np.maximum.accumulate(np.where(q & ~reported, rank, -1000), axis=1)
        fees[exposed] = q.sum(axis=1) + (q & (rank - last <= 3)).sum(axis=1)
    worst = max(worst, int(fees.max()))
    return worst, fees


def assess(batch, y, hold, cuts, plan=None, losses=None):
    actions, queries, reading = batch.transpose(1, 0, 2)
    sites = np.flatnonzero(queries[0])
    demand(len(batch) == 1 + len(sites), "path count")
    correct = actions == y
    ok = correct[0, sites]
    prior = history(ok)
    status = timely(correct, cuts)
    loss = status[0] & ~status[1:]
    missed = loss.any(axis=1)
    counts = (reading == hold).sum(axis=1)
    lower = counts[1:] < counts[0]
    damage = missed | lower
    details = []
    for size in SIZES:
        guard = protect(ok, prior, size)
        skip = ~protect(~ok, prior, size)
        details.append(
            [
                int(guard.sum()),
                int((missed & skip).sum()),
                int((lower & skip).sum()),
                int((damage & skip).sum()),
                int(loss[skip].any(axis=0).sum()),
            ]
        )
    protected = protect(ok, prior, "3")
    saved = protect(~ok, prior, "3")
    worst, fees = extremum(queries, correct, sites, protected, saved)
    if losses is not None:
        for j in np.flatnonzero(damage & ~saved):
            losses.append(witness(correct, counts, cuts, j + 1, prior[j], sites[j], plan))
    helpful = prior[damage & ~ok]
    no_prior = int((helpful >= 1000).sum())
    max_gap = int(helpful[helpful < 1000].max(initial=0))
    stats = [len(sites), int(status[0].sum()), int((damage & ~ok).sum()), no_prior, max_gap, worst]
    return stats, np.asarray(details), fees.astype("<u2").tobytes()


def collect(stats, values):
    summary = np.array(stats)
    totals = summary.sum(axis=0)
    totals[4:] = summary[:, 4:].max(axis=0)
    table = np.sum(values, axis=0)
    valid = totals[1] == 80 and table[4, 3] == 0 and table[4, 0] * 4 <= totals[0]
    return dict(
        counts=totals.tolist(), rules=table.tolist(), peaks=summary[:, 5].tolist(), passed=bool(valid)
    )


def compute(folder, workers, paired=False):
    if paired:
        demand(digest(ROOT / "research/GAP_PAIR_PROTOCOL.md") == GAP_PLAN, "new protocol")
        demand(digest(ROOT / "research/evidence/review-window.json") == GAP_PARENT, "review study")
    demand(digest(ROOT / "research/REVIEW_WINDOW_PROTOCOL.md") == PLAN, "plan")
    demand(digest(ROOT / "research/evidence/second-vote.json") == SOURCE, "parent")
    models, x, original = fixture()
    base = np.argmax(x[:, :, :2], axis=2)
    folder.mkdir(exist_ok=False)
    exe = compile_replay(folder, "native")
    tape = hashlib.sha256()
    accounting = hashlib.sha256()
    all_groups = {}
    reference = None

    def sample(job):
        name, r, i = job
        cuts, plan = offset_plan(name, r) if paired else settings(name, r, i)
        truth = base[i] ^ (np.searchsorted(cuts, np.arange(680), side="right") % 2)
        if not paired and name != "shifted":
            demand(np.array_equal(truth, original[i]), "labels")
        other = (i + 10) % 20
        payload = models[i].tobytes() + x[i].tobytes() + truth.astype("<u8").tobytes()
        payload += x[other].tobytes() + original[other].tobytes() + plan.tobytes()
        data = subprocess.check_output([exe, "instant"], input=payload)
        lost = []
        info = assess(records(data), truth, base[other], cuts, plan, lost if paired else None)
        return data, info, [dict(founder=i + 200, **item) for item in lost]

    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        (folder / "branches.bin.gz").open("xb") as dest,
        gzip.GzipFile(filename="", fileobj=dest, mode="wb", mtime=0, compresslevel=6) as archive,
    ):
        for g, n in (PAIRS if paired else GROUPS).items():
            group = []
            for r in range(n):
                stats, values = [], []
                row_losses = []
                row_hash = hashlib.sha256()
                for blob, (info, rows, fees), examples in pool.map(
                    sample, [(g, r, i) for i in range(20)]
                ):
                    row_hash.update(blob)
                    row_losses.extend(examples)
                    archive.write(blob)
                    tape.update(blob)
                    accounting.update(fees)
                    stats.append(info)
                    values.append(rows)
                item = collect(stats, values)
                if paired:
                    item["losses"] = row_losses
                    if r == 0:
                        if g == "pair":
                            reference = row_hash.digest()
                        else:
                            demand(reference == row_hash.digest(), "shared row")
                group.append(item)
                print(g, r, item["counts"], item["rules"][4], flush=True)
            if g == "existing":
                demand(tape.hexdigest() == OLD, "old trace")
            all_groups[g] = group
    return dict(
        schema="tfcd.gap-pair.v1" if paired else "tfcd.review-window.v1",
        protocol=GAP_PLAN if paired else PLAN,
        parent=GAP_PARENT if paired else SOURCE,
        trace=tape.hexdigest(),
        costs=accounting.hexdigest(),
        columns=list(NAMES),
        rules=list(SIZES),
        counts=["sites", "clean_cuts", "false_success_damage", "no_history", "largest_lag", "peak"],
        groups=all_groups,
        passed=all(row["passed"] for group in all_groups.values() for row in group),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--paired", action="store_true", help="run the two-gap challenge")
    args = p.parse_args()
    filename = "gap-pair.json" if args.paired else "review-window.json"
    write(args.folder / filename, compute(args.folder.resolve(), args.workers, args.paired))
