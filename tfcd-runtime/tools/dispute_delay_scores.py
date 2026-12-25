"""Measure deadlines and retention when a disagreement takes a second round trip."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from dispute_delay_eval import BYTES, DRIVER, PARENT, PLAN, PROGRAM, ROOT, RULES, STUDY
from fault_eval import demand, save
from single_fault_eval import CASES
from single_fault_scores import SWITCHES, read_family, recoveries

from tfcd.artifacts import digest, fixture

SUM = (
    "positions",
    "tickets",
    "asked",
    "unreturned",
    "held",
    "waiting",
    "changed",
    "asked_changed",
    "early_changed",
    "late_changed",
    "misses",
    "late_cases",
    "no_recovery",
    "hold_loss",
    "lost_answers",
    "harm",
    "both",
    "over",
    "slips",
    "same_queries_harm",
    "same_used_loss",
)
PEAK = ("cost", "asked", "batch", "pending", "delay", "drop", "more")
ROW = (
    "fault",
    "t1",
    "t2",
    "t3",
    "t4",
    "frozen",
    "checks",
    "cost",
    "end_pending",
    "peak",
    "changed",
    "during",
    "after",
    "questions",
    "same_used",
    "slips",
)


def raw_block(stream, h, n):
    payload = stream.read(BYTES * (1 + 4 * n))
    demand(len(payload) == BYTES * (1 + 4 * n), "short replay")
    h.update(payload)
    return np.unpackbits(np.frombuffer(payload, dtype="u1"), bitorder="little").reshape(-1, 8, 680)


def slips(hit, when):
    total = np.zeros(len(hit), int)
    for col, start in enumerate(SWITCHES):
        part = hit[:, start : start + 62]
        values = np.pad(part.cumsum(axis=1), ((0, 0), (1, 0)))
        bad = values[:, 20:] - values[:, :-20] < 19
        prior = (when[:, col : col + 1] > 0) & (np.arange(20, 63) > when[:, col : col + 1])
        total += np.any(prior & bad, axis=1)
    return total


def measure(paths, sites, truth, expected, clean, policy):
    clean_q = clean[1].astype(bool)
    count = len(sites)
    demand(len(paths) == count, "missing policy")
    actions, asked, hold = paths[:, :3, :].astype(bool).transpose(1, 0, 2)
    clean_hold = int((clean[2] == expected).sum())
    frozen = (hold == expected).sum(1)
    context = clean_q.copy()
    context[676:] = False
    seen = sites < 676
    if policy == "single":
        used = asked.copy()
        used[:, 676:] = False
        used[np.arange(count), sites] = False
        stable = (used == context).all(1)
        pending = held = np.zeros(count, int)
        peak = np.ones(count, int)
    else:
        used = paths[:, 3].astype(bool)
        stable = (used == context).all(1)
        batch = paths[:, 5] + 2 * paths[:, 6] + 4 * paths[:, 7]
        peak = batch.max(1)
        arrived = np.zeros_like(batch, dtype=int)
        arrived[:, 4:] = asked[:, :-4]
        ready = arrived.copy()
        if policy in ("drop", "ignore"):
            hit = np.flatnonzero(seen)
            ready[hit, sites[hit] + 4] = 0
        queue = (ready.astype(int) - batch).cumsum(1)
        pending = queue.max(1)
        held = queue[:, -1]
        demand((queue >= 0).all() and np.array_equal(used.sum(1), batch.sum(1)), "backlog")
        demand(np.all((hold == clean[2]).all(1) | ~stable), "same learned samples")
    checks = asked.sum(1)
    unreturned = asked[:, 676:].sum(1)
    cost = checks if policy == "single" else 2 * checks + int(policy in ("wait", "alert")) * seen
    same_q = (asked == clean_q).all(1)
    truthfully = actions == truth
    times = recoveries(truthfully)
    slow = (times == 0) | (times > 42)
    miss = slow.any(1)
    hurt = frozen < clean_hold
    x = actions != clean[0]
    early = np.arange(680) <= sites[:, None] + 8
    demand(
        not np.any((x | (asked != clean_q)) & (np.arange(680) <= sites[:, None] + 4)),
        "changed before arrival",
    )
    after = (x & ~early).any(1)
    during = (x & early).any(1)
    base = int(clean_q.sum())
    harm = hurt | miss
    dropped = (clean_hold - frozen).clip(min=0)
    late = slips(truthfully, times)
    total = [
        count,
        cost.sum(),
        checks.sum(),
        unreturned.sum(),
        held.sum(),
        (held > 0).sum(),
        x.any(1).sum(),
        (~same_q).sum(),
        during.sum(),
        after.sum(),
        slow.sum(),
        miss.sum(),
        (times == 0).sum(),
        hurt.sum(),
        dropped.sum(),
        harm.sum(),
        (hurt & miss).sum(),
        (cost > 3 * base).sum(),
        late.sum(),
        (same_q & harm).sum(),
        (stable & hurt).sum(),
    ]
    peakrow = [
        cost.max(),
        checks.max(),
        peak.max(),
        pending.max(),
        times.max(),
        dropped.max(),
        max(0, cost.max() - 3 * base),
    ]
    row = np.column_stack(
        (sites, times, frozen, checks, cost, held, peak, x.any(1), during, after, ~same_q, stable, late)
    )
    return row, np.array(total, int), np.array(peakrow, int), (~slow).all(0)


def summary(records, base):
    result = {}
    for policy, blocks in records.items():
        values = np.zeros(len(SUM), int)
        maxima = np.zeros(len(PEAK), int)
        passed = 0
        examples = []
        h = hashlib.sha256()
        for i, (row, v, peak, ok) in enumerate(blocks):
            values += v
            maxima = np.maximum(maxima, peak)
            passed += int(ok.sum())
            h.update(row.astype("<i4").tobytes())
            limits = row[:, 1:5]
            span = np.where(limits > 0, limits, 681).max(1)
            failed = (span > 42) | (row[:, 5] < base[i][4]) | (row[:, 7] > 3 * base[i][5])
            if failed.any():
                for k in set(
                    [
                        int(np.flatnonzero(failed)[0]),
                        int((span * failed).argmax()),
                        int(row[:, 5].argmin()),
                    ]
                ):
                    if failed[k]:
                        examples.append((int(span[k]), i, row[k].tolist()))
        sample = {}
        if examples:

            def key(e):
                return (e[2][0], e[1])

            a = min(examples, key=key)
            b = min(examples, key=lambda z: (-z[0], *key(z)))
            sample = {"first": [a[1], *a[2]], "slow": [b[1], *b[2]]}
        counts = dict(zip(SUM, values.tolist(), strict=True))
        result[policy] = dict(
            totals=counts,
            peak=dict(zip(PEAK, maxima.tolist(), strict=True)),
            safe=passed,
            ok=not counts["harm"] and not counts["over"],
            trace=h.hexdigest(),
            examples=sample,
        )
    return result


def score(prior, folder):
    stamp = json.loads((folder / "dispute.json").read_bytes())
    ref = ROOT / "research/evidence/single-fault.json"
    demand(digest(STUDY) == PLAN and digest(ref) == PARENT, "pinned input")
    old = json.loads(ref.read_bytes())
    _, raw, y = fixture()
    hold = np.argmax(raw[:, :, :2], axis=2)
    h = hashlib.sha256()
    past = hashlib.sha256()
    archive = folder / "delayed.gz"
    cases = 0
    panels = {}
    with gzip.open(prior, "rb") as p, gzip.open(archive, "rb") as g:
        for label, name, reps in CASES:
            for phase in range(reps):
                base = []
                stats = {s: [] for s in ("single", *RULES)}
                for i in range(20):
                    previous = read_family(p, past)
                    if label == "instant":
                        continue
                    sites = np.flatnonzero(previous[0, 1])
                    block = raw_block(g, h, len(sites))
                    cases += len(block)
                    demand(np.array_equal(previous[0], block[0, :3]), "baseline trajectory")
                    clean = block[0]
                    scores = clean[0] == y[i]
                    times = recoveries(scores[None, :])
                    demand((times > 0).all() and (times <= 42).all(), "missed clean deadline")
                    expected = hold[(i + 10) % 20]
                    base.append(
                        [
                            *times[0].tolist(),
                            int((clean[2] == expected).sum()),
                            len(sites),
                            int(slips(scores[None, :], times)[0]),
                        ]
                    )
                    for k, policy in enumerate(stats):
                        paths = previous[1:] if k == 0 else block[k::4]
                        stats[policy].append(measure(paths, sites, y[i], expected, clean, policy))
                if label == "instant":
                    continue
                check = summary(stats, base)
                checks = sum(b[5] for b in base)
                oldline = old["groups"][label + "/" + name]["schedules"][phase]["totals"]
                demand(
                    check["single"]["totals"]["misses"] == oldline["lost"]
                    and checks == oldline["clean_checks"],
                    "single position",
                )
                key = name + "/" + str(phase)
                panels[key] = dict(
                    base=base,
                    single_positions=checks,
                    raw_votes=2 * checks,
                    upfront=3 * checks,
                    policies=check,
                )
                print(
                    key,
                    [(mode, v["safe"], v["totals"]["hold_loss"]) for mode, v in check.items()],
                    flush=True,
                )
        demand(not p.read(1) and not g.read(1) and past.hexdigest() == old["trace"], "stream identity")
    demand(
        stamp
        == dict(
            protocol=PLAN,
            parent=PARENT,
            driver=DRIVER,
            program=digest(PROGRAM),
            paths=cases,
            trace=h.hexdigest(),
            archive=digest(archive),
        ),
        "provenance",
    )
    return dict(
        schema="tfcd.dispute-delay.v1",
        protocol=PLAN,
        inputs=stamp,
        parent=old["trace"],
        panels=panels,
        fields=list(ROW),
        main="wait",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("prior", "folder", "out"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    save(args.out, score(args.prior, args.folder))
