"""Score a hard ceiling on original requests, pricing follow-ups separately."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from resolve_split_scores import decode, overhead, split_records
from shifted_delay_scores import apply_changes
from ticket_cap_eval import (
    BYTES,
    COUNT,
    HEADER,
    PARENT,
    PLAN,
    PROGRAM_SHA,
    ROOT,
    cut_code,
    flips,
    mask,
    matches,
    positions,
    verify_source,
)

from tfcd.artifacts import digest, fixture

ORIGINAL = ROOT / "research/evidence/resolve-split.json"
FIELDS = (
    "founder",
    "layout",
    "split",
    "r1",
    "r2",
    "r3",
    "r4",
    "slips",
    "hold",
    "self_hold",
    "previous_hold",
    "queries",
    "tickets",
    "previous_tickets",
    "last",
    "first_skipped",
    "write_peak",
    "pending",
)
LATE = ("recovery", "queries", "last", "hold", "opposite_hold")


def tail(paths, phase):
    asked = paths[:, 1].astype(bool)
    alarms = paths[:, 4].astype(bool)
    intents = np.broadcast_to(mask("delayed", phase, 0).astype(bool), asked.shape).copy()
    for k in (1, 2, 3):
        intents[:, k:] |= alarms[:, :-k]
    intents[:, 676:] = False
    demand(np.array_equal(asked, intents & (np.cumsum(intents, 1, dtype=np.int16) <= 232)), "cap")
    skipped = intents & ~asked
    last = 679 - asked[:, ::-1].argmax(1)
    first = np.where(skipped.any(1), skipped.argmax(1), 680)
    demand((last < first).all(), "skipped before last query")
    return last, first


def ticket_count(queries, split):
    return queries * 3 + 2 * ((split >= 0) & (split <= 671))


def coverage(paths, keys, changes, phase):
    ends, burst = overhead(paths, len(keys), changes)
    demand(not ends.any(), "tail charge")
    last, skip = (np.repeat(x[:, None], len(keys), axis=1) for x in tail(paths, phase))
    if changes:
        lt, sk = tail(decode(b"".join(b for _, _, b in changes)), phase)
        for k, (j, cols, _) in enumerate(changes):
            last[j, cols] = lt[k]
            skip[j, cols] = sk[k]
    return last, skip, burst


def fifth(data, source, hold):
    paths = decode(data)
    hits = paths[:, 0, 640:] != source[640:]
    good = np.lib.stride_tricks.sliding_window_view(hits, 20, axis=1).sum(2) >= 19
    count = paths[:, 1].sum(1)
    last = 679 - paths[:, 1, ::-1].argmax(1)
    correct = (paths[:, 2] == hold).sum(1)
    elapsed = np.where(good.any(1), good.argmax(1) + 20, 0)
    demand(np.array_equal(paths[0, 0, :160], paths[1, 0, :160]), "early fifth control")
    return np.stack([elapsed, count, last, correct, 680 - correct], 1).astype(int).tolist()


def reference(f, hint, task, source, hold, packed):
    paid = np.full(COUNT, -1, int)
    target = np.zeros(COUNT, int)
    stamp = hashlib.sha256()
    for _ in range(hint[0]):
        header = f.read(HEADER.size)
        data = f.read(BYTES)
        demand(len(header) == HEADER.size and len(data) == BYTES, "short control")
        stamp.update(header)
        stamp.update(data)
        t, k, n, count = HEADER.unpack(header)
        demand(t == task and k == paid.argmin() and paid[k] == -1, "previous order")
        same = matches(data, k, packed)
        demand(same[k] and (paid[same] == -1).all() and same.sum() == count, "previous layout")
        row = decode(data)[0]
        demand(row[1].sum() == n and not row[1, 676:].any(), "previous price")
        paid[same] = 3 * n
        target[same] = (row[2] == hold).sum()
    extra = f.read(2 * BYTES)
    stamp.update(extra)
    demand(len(extra) == 2 * BYTES and (paid > 0).all() and stamp.hexdigest() == hint[1], "price tape")
    return paid, target, fifth(extra, source, hold)


def blank():
    return [Counter(), {}, {}]


def add(
    bucket,
    owner,
    keys,
    faults,
    delays,
    dips,
    score,
    counts,
    last,
    skipped,
    peak,
    previous,
    old_hold,
    clean_hold,
    stop,
    stamp,
):
    total, limits, examples = bucket
    cost = ticket_count(counts, faults[:, None])
    miss = (delays == 0) | (delays > 42)
    slow = np.where(delays, delays, 681).max(2)
    dip = dips.sum(2)
    diff = cost - previous
    later = faults[:, None] >= 672
    # A late split also holds up any subsequent receipt behind it.
    pending = np.where(later, counts - np.arange(len(counts))[:, None], 0)
    # On a split row the origin is the r-th clean query, even if the later schedule diverges.
    if faults[0] >= 0:
        demand((pending >= 0).all(), "pending")
    drop = clean_hold - score
    lower = old_hold - score
    early = skipped < stop
    bad = miss.any(2) | (dip > 0) | (drop > 0) | (diff > 0)
    total.update(
        paths=cost.size,
        late=int(miss.any(2).sum()),
        misses=int(miss.sum()),
        none=int((delays == 0).sum()),
        slipped=int((dip > 0).sum()),
        slips=int(dip.sum()),
        lower=int((drop > 0).sum()),
        lower_previous=int((lower > 0).sum()),
        over=int((diff > 0).sum()),
        bad=int(bad.sum()),
        queries=int(counts.sum()),
        tickets=int(cost.sum()),
        previous_tickets=int(previous.sum()) * len(counts),
        burst=int((peak > 1).sum()),
        capped=int((counts == 232).sum()),
        skipped=int((skipped < 680).sum()),
        before_end=int(early.sum()),
        unresolved=int(later.sum()) * len(keys),
        pending=int(pending.sum()),
    )
    for name, v in dict(
        last=last,
        first_skipped=skipped,
        queries=counts,
        price=cost,
        previous=previous,
        excess=diff,
        delay=slow,
        write=peak,
        drop=drop,
        drop_previous=lower,
        pending=pending,
    ).items():
        a, b = int(v.min()), int(v.max())
        low, high = limits.get(name, (a, b))
        limits[name] = [min(a, low), max(b, high)]
    for name, v in dict(
        slowest=slow,
        earliest=-last,
        skipped=-skipped,
        excess=diff,
        write=peak,
        drop=drop,
        pending=pending,
    ).items():
        j, k = divmod(int(v.argmax()), len(keys))
        if name not in examples or int(v[j, k]) > examples[name][0]:
            record = [
                owner + 200,
                keys[k],
                faults[j],
                *delays[j, k],
                dip[j, k],
                score[j, k],
                clean_hold[k],
                old_hold[k],
                counts[j, k],
                cost[j, k],
                previous[k],
                last[j, k],
                skipped[j, k],
                peak[j, k],
                pending[j, k],
            ]
            examples[name] = (int(v[j, k]), list(map(int, record)))
    for element in (
        keys,
        faults,
        delays,
        dips,
        score,
        counts,
        cost,
        last,
        skipped,
        peak,
        previous,
        old_hold,
        pending,
    ):
        stamp.update(np.asarray(element, dtype="<i2").tobytes())


def report(row):
    total, limits, examples = row
    return dict(totals=dict(total), limits=limits, examples={k: v[1] for k, v in examples.items()})


def family(f, hint, task, rows, source, hold, packed, layout, codes, previous, old_hold):
    rest = np.ones(COUNT, bool)
    digest_raw = hashlib.sha256()
    digest_values = hashlib.sha256()
    histories = expanded = 0
    for _ in range(hint[0]):
        block = f.read(HEADER.size)
        demand(len(block) == HEADER.size, "header")
        owner, k, n, count = HEADER.unpack(block)
        demand(task == owner and 217 <= n <= 232 and rest.any() and k == rest.argmax(), "group")
        data = f.read(BYTES * (n + 1))
        digest_raw.update(block)
        digest_raw.update(data)
        demand(len(data) == BYTES * (n + 1), "incomplete trajectory")
        same = matches(data[:BYTES], k, packed)
        demand(same[k] and same.sum() == count and rest[same].all(), "coverage")
        rest[same] = False
        keys = np.flatnonzero(same)
        paths = decode(data)
        sites = np.flatnonzero(paths[0, 1])
        demand(len(sites) == n, "control sites")
        changes = split_records(f, digest_raw, keys, codes, data)
        times, slips, hits, queries = apply_changes(paths, source, hold, layout[same], changes)
        end, skip, peak = coverage(paths, keys, changes, task // 20)
        demand((skip >= layout[same, 3]).all(), "pre-cut censoring")
        for name, ix, faults in (("clean", slice(1), np.array([-1])), ("split", slice(1, None), sites)):
            add(
                rows[name],
                owner % 20,
                keys,
                faults,
                times[ix],
                slips[ix],
                hits[ix],
                queries[ix],
                end[ix],
                skip[ix],
                peak[ix],
                previous[same],
                old_hold[same],
                hits[0],
                layout[same, 3] + 62,
                digest_values,
            )
        histories += len(paths) + len(changes)
        expanded += len(paths) * count
    demand(not rest.any() and [histories, expanded, digest_raw.hexdigest()] == hint[1:], "history stamp")
    return digest_values.hexdigest()


def read(folder, name, schema):
    tape = folder / (name + ".gz")
    d = json.loads((folder / (name + ".json")).read_bytes())
    demand(
        len(d["families"]) == 80
        and d
        == dict(
            schema=schema,
            protocol=PLAN,
            parent=PARENT,
            driver=PROGRAM_SHA,
            archive=digest(tape),
            families=d["families"],
        ),
        "manifest",
    )
    return tape, d


def score(folder, reference_dir):
    verify_source()
    tape, meta = read(folder, "tickets", "tfcd.ticket-cap-history.v1")
    prices, info = read(reference_dir, "prices", "tfcd.ticket-cap-reference.v1")
    old = json.loads(ORIGINAL.read_bytes())["panels"]
    _, x, _ = fixture()
    source = np.argmax(x[:, :, :2], axis=2).astype("u1")
    layout = positions()
    packed = np.packbits(flips(layout), axis=1, bitorder="little")
    codes = cut_code(flips(layout))
    panels = []
    records = []
    checks = []
    with gzip.open(tape, "rb") as f, gzip.open(prices, "rb") as g:
        for p in range(4):
            result = {name: blank() for name in ("clean", "split")}
            for i in range(20):
                task = p * 20 + i
                hold = source[(i + 10) % 20]
                budget, target, extra = reference(
                    g, info["families"][task], task, source[i], hold, packed
                )
                records.append(extra)
                checks.append(
                    family(
                        f,
                        meta["families"][task],
                        task,
                        result,
                        source[i],
                        hold,
                        packed,
                        layout,
                        codes,
                        budget,
                        target,
                    )
                )
            panel = {name: report(row) for name, row in result.items()}
            demand(
                panel["clean"]["totals"]["previous_tickets"] == old[p]["clean"]["totals"]["trimmed"],
                "old comparison",
            )
            print(p, [v["totals"]["bad"] for v in panel.values()], panel["split"]["limits"], flush=True)
            panels.append(panel)
        demand(not f.read(1) and not g.read(1), "trailing bytes")
    return dict(
        schema="tfcd.ticket-cap.v1",
        protocol=PLAN,
        inputs=meta,
        reference=info,
        fields=FIELDS,
        panels=panels,
        checksum=checks,
        fifth=dict(arms=["capped", "open"], fields=LATE, records=records),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "reference", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    save(a.output, score(a.folder, a.reference))
