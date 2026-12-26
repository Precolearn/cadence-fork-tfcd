"""Independently reconstruct capped work, source deadlines, split partitions and every score."""

import argparse
import gzip
import hashlib
import json
import struct
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_resolve_split import finite, replay
from check_shifted_delay import LAYOUT, ORIGINS, intervals, label, recover
from check_single_fault import base_mask
from check_validity import ROOT, require, sha
from ticket_cap_eval import build

from tfcd.artifacts import fixture


def decode(data):
    b = np.frombuffer(data, "u1").reshape(-1, 8, 85)
    return np.unpackbits(b[:, :, ::-1], axis=2)[:, :, ::-1].astype(bool)


def trace(block, sites, phase, truth, target, cap=232, width=3, dense=64, reserve=False):
    sent, asked, frozen, kept, alarm, b0, b1, b2 = block.transpose(1, 0, 2)
    time = np.arange(680, dtype=np.int16)
    returns = np.broadcast_to(time + 4, asked.shape).copy()
    flags = np.zeros(asked.shape, bool)
    charge = 3 * asked
    wrong = asked & (sent != truth)
    i = np.flatnonzero(sites >= 0)
    j = sites[i]
    require(len(asked) == len(sites) and (j <= 675).all() and asked[i, j].all(), "origin")
    wrong[i, j] = True
    flags[:, 4:] = wrong[:, :-4]
    retry = j < 672
    charge[i[retry], j[retry] + 4] += 2
    returns[i, j] += 4
    redo = (sent[i, j] != truth[j]) & retry
    flags[i[redo], j[redo] + 8] = True
    require(np.array_equal(alarm, flags) and charge.max() <= 5, "arrival or price")
    # Evaluate requests against a rolling count of alerts. Do not read the saved query flag
    # to compute the number of ordinary requests that still fit.
    prior = np.zeros((len(sent), 681), np.int16)
    np.cumsum(flags, axis=1, out=prior[:, 1:])
    normal = (base_mask(phase, 0, 4) if dense == 64 else ((time < dense) | (time % 4 == phase))) & (
        time < 676
    )
    demand = (prior[:, :-1] != prior[:, np.maximum(time - width, 0)]) | normal
    demand[:, 676:] = False
    rank = np.cumsum(demand, axis=1, dtype=np.int16)
    if reserve:
        rank += normal.sum() - normal.cumsum()
    selected = demand & (rank <= cap)
    if reserve:
        selected |= normal
    require(np.array_equal(asked, selected), "schedule")
    returns = np.maximum.accumulate(returns, axis=1)
    require(not (kept & (~asked | (returns >= 680))).any(), "blocked write")
    a, b = np.nonzero(kept)
    writes = np.bincount(a * 680 + returns[a, b], minlength=asked.size).reshape(asked.shape)
    require(writes.max() <= 5 and np.array_equal(writes, b0 + 2 * b1 + 4 * b2), "settlement")
    count = asked.sum(1)
    last = (asked * time).max(1)
    skipped = np.where(demand & ~asked, time, 680).min(1)
    pending = np.count_nonzero(asked & (returns >= 680), axis=1)
    return np.column_stack(
        (count, charge.sum(1), last, skipped, writes.max(1), (frozen == target).sum(1), pending)
    )


def baseline(stream, info, task, base, hold):
    stamp = hashlib.sha256()
    budgets = np.zeros(4096, int)
    accuracy = np.zeros(4096, int)
    for _ in range(info[0]):
        data = stream.read(688)
        stamp.update(data)
        require(len(data) == 688, "control row")
        t, k, n, size = struct.unpack_from("<4H", data)
        require(t == task and 0 <= k < 4096 and k == budgets.argmin(), "control header")
        rows = decode(data[8:])
        stats = trace(rows, np.array([-1]), t // 20, label(base, LAYOUT[k]), hold, 680, 2)[0]
        keys = intervals(rows[0, 1], LAYOUT[k])
        require(len(keys) == size and not budgets[keys].any() and stats[0] == n, "control coverage")
        budgets[keys] = stats[1]
        accuracy[keys] = stats[5]
    data = stream.read(1360)
    stamp.update(data)
    require(len(data) == 1360 and (budgets > 0).all() and stamp.hexdigest() == info[1], "control end")
    truth = label(base, [160, 300, 420, 560, 640])
    extra = []
    for r, limit in zip(decode(data), (232, 680), strict=True):
        st = trace(r[None], np.array([-1]), task // 20, truth, hold, limit)[0]
        first = next(
            (
                end - 640
                for end in range(660, 681)
                if np.count_nonzero(r[0, end - 20 : end] != truth[end - 20 : end]) <= 1
            ),
            0,
        )
        extra.append(list(map(int, [first, st[0], st[2], st[5], np.count_nonzero(r[2] != hold)])))
    return budgets, accuracy, extra


def expand(stream, h, block, sites, phase, base, hold, k, ids):
    # A query at s distinguishes cuts j and k exactly when min(j,k) <= s < max(j,k).
    valid = np.ones((len(ids), len(block)), bool)
    for col, origin in enumerate(ORIGINS):
        prefix = np.zeros((8, len(block)), np.int16)
        np.cumsum(block[:, 1, origin : origin + 7].T, axis=0, out=prefix[1:])
        valid &= prefix[LAYOUT[ids, col] - origin] == prefix[LAYOUT[k, col] - origin]
    require(valid[:, 0].all(), "control split")
    header = stream.read(4)
    require(len(header) == 4, "patch count")
    n = int.from_bytes(header, "little")
    require(n <= np.count_nonzero(~valid), "patch bound")
    body = stream.read(n * 684)
    require(len(body) == n * 684, "patch block")
    h.update(header)
    h.update(body)
    reps = block.copy()
    stats = trace(block, np.r_[-1, sites], phase, label(base, LAYOUT[k]), hold)
    metrics = np.repeat(stats[None], len(ids), axis=0)
    times, dips = recover(block[:, 0], base, LAYOUT[ids])
    if n:
        rows = np.frombuffer(body, "u1").reshape(n, 684)
        patch = decode(rows[:, 4:].tobytes())
        also, again = recover(patch[:, 0], base, LAYOUT[ids])
        for z, row in enumerate(patch):
            slot, where = struct.unpack_from("<2H", body, z * 684)
            require(0 < slot < len(block) and where in ids, "patch position")
            keys = np.isin(ids, intervals(row[1], LAYOUT[where]))
            require(keys.any() and not valid[keys, slot].any(), "patch overlap")
            valid[keys, slot] = True
            j = sites[slot - 1]
            require(np.array_equal(row[:2, : j + 5], block[0, :2, : j + 5]), "early alternate")
            metrics[keys, slot] = trace(
                row[None], np.array([j]), phase, label(base, LAYOUT[where]), hold
            )[0]
            times[keys, :, slot] = also[keys, :, z]
            dips[keys, :, slot] = again[keys, :, z]
            if keys[-1]:
                reps[slot] = row
    require(valid.all(), "incomplete family")
    return metrics.transpose(1, 0, 2), times.transpose(2, 0, 1), dips.transpose(2, 0, 1), n, reps


def reconcile(bucket, task, ids, fault, values, times, dips, previous, baseline_hold, home, signature):
    counts, bounds, examples = bucket
    q, c, last, skip, peak, retained, pending = values.transpose(2, 0, 1)
    for a in [
        ids,
        fault,
        times,
        dips,
        retained,
        q,
        c,
        last,
        skip,
        peak,
        previous,
        baseline_hold,
        pending,
    ]:
        signature.update(a.astype("<i2").tobytes())
    finish = LAYOUT[ids, -1] + 62
    slow = np.where(times > 0, times, 681).max(axis=2)
    slips = np.count_nonzero(dips, axis=2)
    low = home - retained
    old = baseline_hold - retained
    gap = c - previous
    counts.update(
        paths=q.size,
        queries=int(q.sum()),
        tickets=int(c.sum()),
        pending=int(pending.sum()),
        previous_tickets=int(np.broadcast_to(previous, q.shape).sum()),
    )
    for key, cond in dict(
        late=slow > 42,
        misses=(times > 42) | (times < 1),
        none=times == 0,
        slipped=slips != 0,
        slips=dips,
        lower=low > 0,
        lower_previous=old > 0,
        over=gap > 0,
        bad=~((slow <= 42) & (slips == 0) & (low <= 0) & (gap <= 0)),
        burst=peak >= 2,
        capped=q == 232,
        skipped=skip != 680,
        before_end=skip < finish,
        unresolved=pending > 0,
    ).items():
        counts[key] += int(np.count_nonzero(cond))
    for key, values in zip(
        (
            "queries",
            "price",
            "last",
            "first_skipped",
            "write",
            "previous",
            "delay",
            "pending",
            "drop_previous",
            "drop",
            "excess",
        ),
        (q, c, last, skip, peak, previous, slow, pending, old, low, gap),
        strict=True,
    ):
        bounds.setdefault(key, []).append((int(np.min(values)), int(np.max(values))))
    for key, mat in zip(
        ("pending", "drop", "write", "excess", "skipped", "earliest", "slowest"),
        (pending, low, peak, gap, -skip, -last, slow),
        strict=True,
    ):
        extreme = int(mat.max())
        if key not in examples or extreme > examples[key][0]:
            i, j = np.unravel_index(np.argmax(mat), mat.shape)
            record = [
                task % 20 + 200,
                ids[j],
                fault[i],
                *times[i, j],
                slips[i, j],
                retained[i, j],
                home[j],
                baseline_hold[j],
                q[i, j],
                c[i, j],
                previous[j],
                last[i, j],
                skip[i, j],
                peak[i, j],
                pending[i, j],
            ]
            examples[key] = (extreme, list(map(int, record)))


def fold(bucket):
    total, bounds, examples = bucket
    return dict(
        totals=dict(total),
        limits={
            name: [min(v[0] for v in pairs), max(v[1] for v in pairs)] for name, pairs in bounds.items()
        },
        examples={name: pair[1] for name, pair in examples.items()},
    )


def witness(program, task, k, blob):
    models, x, unused = fixture()
    phase, i = divmod(task, 20)
    other = (i + 10) % 20
    truth = label(x[i, :, 1] > x[i, :, 0], LAYOUT[k])
    payload = b"".join(
        a.tobytes()
        for a in (
            models[i],
            x[i],
            truth.astype("<u8"),
            x[other],
            unused[other],
            base_mask(phase, 0, 4).astype("u1"),
        )
    )
    require(subprocess.check_output([program], input=payload) == blob, "nonrepresentative C history")
    lib = program.parent / "target/release/libtfcd_s1.so"
    rows = decode(blob)
    sites = np.flatnonzero(rows[0, 1])
    total = 0
    for slot in [0, 1 + int(np.searchsorted(sites, LAYOUT[k, task % 4])), len(sites)]:
        fault = -1 if slot == 0 else int(sites[slot - 1])
        total += replay(
            lib, models[i], x[i], x[other], rows[slot], fault, "alert" if slot else "clean", truth
        )
    return len(rows), total


def family(f, hint, task, panels, base, target, prices, held, pool, exe):
    sha_in = hashlib.sha256()
    sha_out = hashlib.sha256()
    seen = set()
    direct = None
    rows = expanded = 0
    for _ in range(hint[0]):
        header = f.read(8)
        require(len(header) == 8, "family start")
        t, k, n, count = struct.unpack("<4H", header)
        require(t == task and k == min(set(range(4096)) - seen) and 217 <= n <= 232, "group header")
        raw = f.read((n + 1) * 680)
        require(len(raw) == (n + 1) * 680, "group length")
        sha_in.update(header)
        sha_in.update(raw)
        paths = decode(raw)
        ids = intervals(paths[0, 1], LAYOUT[k])
        sites = np.flatnonzero(paths[0, 1])
        require(len(ids) == count and seen.isdisjoint(ids) and len(sites) == n, "partition")
        seen.update(ids.tolist())
        changed = (paths[1:, 0] != paths[0, 0]) | (paths[1:, 1] != paths[0, 1])
        require(not np.any(changed & (np.arange(680) <= sites[:, None] + 4)), "premature difference")
        values, times, dips, more, example = expand(
            f, sha_in, paths, sites, task // 20, base, target, k, ids
        )
        if direct is None and count > 1:
            direct = pool.submit(
                witness, exe, task, int(ids[-1]), np.packbits(example, bitorder="little").tobytes()
            )
        for name, part, where in [("clean", slice(1), np.array([-1])), ("split", slice(1, None), sites)]:
            reconcile(
                panels[name],
                task,
                ids,
                where,
                values[part],
                times[part],
                dips[part],
                prices[ids],
                held[ids],
                values[0, :, 5],
                sha_out,
            )
        rows += len(paths) + more
        expanded += len(paths) * count
    require(
        len(seen) == 4096 and direct is not None and hint[1:] == [rows, expanded, sha_in.hexdigest()],
        "family end",
    )
    return direct, sha_out.hexdigest()


def manifests(root, name, tag, protocol):
    tape = root / (name + ".gz")
    info = json.loads((root / (name + ".json")).read_bytes())
    require(
        len(info["families"]) == 80
        and info
        == dict(
            schema="tfcd.ticket-cap-" + tag + ".v1",
            protocol=protocol,
            parent=sha(ROOT / "research/evidence/resolve-split.json"),
            driver=sha(ROOT / "tools/ticket_cap.c"),
            archive=sha(tape),
            families=info["families"],
        ),
        "inputs",
    )
    return tape, info


def verify(folder, reference, saved, workers):
    require(1 <= workers <= 8, "workers")
    plan = sha(ROOT / "research/TICKET_CAP_PROTOCOL.md")
    history, meta = manifests(folder, "tickets", "history", plan)
    control, ref = manifests(reference, "prices", "reference", plan)
    _, x, _ = fixture()
    base = x[:, :, 1] > x[:, :, 0]
    results = []
    signature = []
    late = []
    previous = json.loads((ROOT / "research/evidence/resolve-split.json").read_bytes())["panels"]
    print("Verified ballot cases", finite(), flush=True)
    total = api = 0
    with (
        TemporaryDirectory() as tmp,
        gzip.open(history, "rb") as f,
        gzip.open(control, "rb") as g,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        program = build(Path(tmp))
        for phase in range(4):
            data = {k: (Counter(), {}, {}) for k in ("clean", "split")}
            jobs = []
            for i in range(20):
                task = phase * 20 + i
                hold = base[(i + 10) % 20]
                cost, hits, extra = baseline(g, ref["families"][task], task, base[i], hold)
                late.append(extra)
                job, code = family(
                    f, meta["families"][task], task, data, base[i], hold, cost, hits, pool, program
                )
                jobs.append(job)
                signature.append(code)
            for job in jobs:
                c, r = job.result()
                total += c
                api += r
            panels = {k: fold(row) for k, row in data.items()}
            require(
                panels["clean"]["totals"]["previous_tickets"]
                == previous[phase]["clean"]["totals"]["trimmed"],
                "control total",
            )
            results.append(panels)
            print("Reconciled", phase, total, api, flush=True)
        require(not f.read(1) and not g.read(1), "trailing bytes")
    result = dict(
        schema="tfcd.ticket-cap.v1",
        protocol=plan,
        inputs=meta,
        reference=ref,
        fields=[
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
        ],
        panels=results,
        checksum=signature,
        fifth=dict(
            arms=["capped", "open"],
            fields=["recovery", "queries", "last", "hold", "opposite_hold"],
            records=late,
        ),
    )
    require(
        result == json.loads(saved.read_bytes()), "all counts, peaks, per-layout metrics and examples"
    )
    print("Verified", total, "nonrepresentative C trajectories and", api, "API histories.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "reference", "saved"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    verify(**vars(p.parse_args()))
