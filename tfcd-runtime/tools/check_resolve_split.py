"""Independently audit conditional ballot availability, delays, layout partitions and peak costs."""

import argparse
import gzip
import hashlib
import itertools
import json
import struct
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_double_receipt import read
from check_issued_outcome import action
from check_shifted_delay import LAYOUT, ORIGINS, RULES, intervals, label, recover
from check_single_fault import base_mask
from check_validity import ROOT, require, sha
from resolve_split_eval import build

from tfcd.artifacts import fixture
from tfcd.session import AuditSession


def ballots(events, defective, retry):
    """Addresses are (issue index, voter), where voters 3 and 4 exist only on the first split."""
    first = None
    decoded = []
    actual = set()
    for j, answer in enumerate(events):

        def collect(k, j=j, answer=answer):
            actual.add((j, k))
            return answer ^ ((j, k) in defective)

        initial = sum(collect(k) for k in range(3))
        if initial in (1, 2) and first is None:
            first = j
            if retry:
                decoded.append(initial + collect(3) + collect(4) >= 3)
            else:
                decoded.append(None)
        else:
            decoded.append(initial >= 2)
    require(set(defective) <= actual, "nonexistent additional ballot")
    return first, decoded


def finite():
    checked = 0
    for length in range(1, 5):
        original = list(itertools.product(range(length), range(3)))
        for bits in itertools.product((False, True), repeat=length):
            for size in range(3):
                for faults in itertools.combinations(original, size):
                    j = min((v[0] for v in faults), default=None)
                    for retry in [False, True]:
                        extra = [()]
                        if retry and len(faults) == 1:
                            extra.extend([((j, 3),), ((j, 4),)])
                        for supplemental in extra:
                            index, got = ballots(bits, faults + supplemental, retry)
                            want = list(bits)
                            if not retry and j is not None:
                                want[j] = None
                            require(index == j and want == got, "two-fault reduction")
                            checked += 1
    return checked


def timeline(block, where, mode, phase, truth):
    actions, asked, _, kept, alarm, b0, b1, b2 = block.transpose(1, 0, 2)
    t = np.arange(680)
    arrivals = np.broadcast_to(t + 4, asked.shape).copy()
    fails = (actions != truth) & asked
    triggers = np.zeros_like(asked)
    if mode != "clean":
        index = np.arange(len(where))
        require(asked[index, where].all(), "missing split query")
        fails[index, where] = mode in ("alert", "drop")
        if mode in ("wait", "alert"):
            second = where + 8
            ok = (second < 680) & (actions[index, where] != truth[where])
            triggers[index[ok], second[ok]] = True
            arrivals[index, where] = second
            np.maximum.accumulate(arrivals, axis=1, out=arrivals)
        else:
            arrivals[index, where] = 680
    triggers[:, 4:] |= fails[:, :-4]
    expected = np.broadcast_to(base_mask(phase, 0, 4), asked.shape).copy()
    expected[:, 1:] |= triggers[:, :-1]
    expected[:, 2:] |= triggers[:, :-2]
    require(
        np.array_equal(triggers, alarm) and np.array_equal(expected, asked), "signal or added queries"
    )
    require(not np.any(kept & (~asked | (arrivals >= 680))), "invalid write")
    i, j = np.nonzero(kept)
    offsets = 680 * i + arrivals[i, j]
    writes = np.bincount(offsets, minlength=asked.size).reshape(asked.shape)
    require(np.array_equal(writes, b0.astype(int) + 2 * b1 + 4 * b2) and writes.max() <= 5, "write times")


def replay(lib, model, x, held, record, fault, name, truth):
    sent, asked, target, used, _, p, q, r = record
    live = AuditSession(model, library=lib, guarded=True)
    pending = seed = checkpoint = None

    def fork(point):
        if checkpoint is None:
            copy = AuditSession(model, library=lib, guarded=True)
            if seed is not None:
                action(copy, x[seed], None)
        else:
            copy = AuditSession.restore(model, checkpoint, library=lib)
        return copy, action(copy, point, pending)

    queue = []
    expected = np.zeros(680, bool)
    for t, point in enumerate(x):
        _, issued = fork(point)
        require(issued.action == sent[t], "native issue")
        j = t - 4
        if j >= 0 and asked[j]:
            if j != fault:
                queue.append((j, t))
            elif name in ("wait", "alert"):
                queue.append((j, t + 4))
        writes = 0
        while queue and queue[0][1] <= t:
            a, _ = queue.pop(0)
            _, again = fork(x[a])
            if again.action == sent[a]:
                require(action(live, x[a], pending).action == sent[a], "native write")
                writes += 1
                expected[a] = True
                pending = bool(sent[a] == truth[a])
                if seed is None:
                    seed = a
                else:
                    checkpoint = live.checkpoint()
        require(writes == int(p[t]) + 2 * int(q[t]) + 4 * int(r[t]), "FIFO delivery")
    require(np.array_equal(expected, used), "eligibility")
    finish, obs = fork(held[0])
    before = finish.checkpoint()
    require(
        [finish.recall(z, obs.context) for z in held] == target.tolist()
        and before == finish.checkpoint(),
        "hold",
    )
    return 1


def fixed_run(program, model, points, truth, other, unused, phase, blob):
    mask = base_mask(phase, 0, 4)
    payload = b"".join(
        a.tobytes() for a in (model, points, truth.astype("<u8"), other, unused, mask.astype("u1"))
    )
    require(
        subprocess.check_output([program], input=payload) == blob, "C replay at nonrepresentative cut"
    )
    lib = program.parent / "target/release/libtfcd_s1.so"
    data = np.unpackbits(np.frombuffer(blob, "u1"), bitorder="little").reshape(-1, 8, 680).astype(bool)
    sites = np.flatnonzero(data[0, 1])
    checks = replay(lib, model, points, other, data[0], -1, "clean", truth)
    for m, t in enumerate((160, 296, 416, 560)):
        k = int(np.searchsorted(sites, t))
        checks += replay(
            lib, model, points, other, data[4 * k + 1 + m], int(sites[k]), RULES[1 + m], truth
        )
    return len(data), checks


def counts(paths):
    return np.stack(
        (
            paths[:, 1].sum(1),
            paths[:, 1, :676].sum(1),
            (paths[:, 5].astype(int) + 2 * paths[:, 6] + 4 * paths[:, 7]).max(1),
        ),
        axis=-1,
    ).astype(np.int16)


def gather(rec, name, owner, keys, errors, hits, times, dips, original, expenses, clean):
    totals, maxima, bad, examples = rec
    n, accepted, peak = expenses.transpose(2, 0, 1)
    n0, paid0, _ = map(int, clean)
    full = 3 * n
    price = 3 * accepted
    retry = name in ("wait", "alert")
    if retry:
        full[:, errors + 4 < 680] += 2
        price[:, errors + 8 < 680] += 2
    extra = price - 3 * n0
    extra_paid = full - 3 * n0
    fair = price - 3 * paid0
    hold_loss = original - hits
    good = (times > 0) & (times <= 42)
    late = ~good.all(1)
    slip = dips.sum(1)
    broken = late | (hold_loss > 0) | (slip != 0)
    cost = extra > 0
    fail = broken | cost
    for seen, flags in zip(bad, [broken, cost, fail], strict=True):
        seen.update(keys[flags.any(1)].tolist())
    width = len(keys)
    totals.update(
        paths=late.size,
        late=int(late.sum()),
        misses=int(good.size - good.sum()),
        none=int((times == 0).sum()),
        slips=int(dips.sum()),
        slipped=int((slip != 0).sum()),
        lower=int((hits < original).sum()),
        control=int(broken.sum()),
        over=int(cost.sum()),
        over_trimmed=int((fair > 0).sum()),
        over_full=int((extra_paid > 0).sum()),
        bad=int(fail.sum()),
        tickets=int(price.sum()),
        paid=int(full.sum()),
        baseline=3 * n0 * late.size,
        trimmed=3 * paid0 * late.size,
        unresolved=width * sum(1 for t in errors if retry and t + 4 < 680 <= t + 8),
        unseen=width * int((errors + 4 >= 680).sum()),
        burst=int((peak >= 2).sum()),
    )
    fields = dict(
        delay=times,
        drop=hold_loss,
        added=n - n0,
        write=peak,
        cost=price,
        excess=extra,
        excess_trimmed=fair,
        excess_full=extra_paid,
    )
    for key, val in fields.items():
        maxima[key] = max(maxima.get(key, -10000), int(val.max()))
    for key, mat in dict(
        slow=np.where(times == 0, 681, times).max(1),
        loss=hold_loss,
        slips=slip,
        excess=extra,
        trimmed=fair,
        full=extra_paid,
        write=peak,
    ).items():
        value = int(mat.max())
        if key in examples and value < examples[key][0]:
            continue
        x = int((mat.max(0) == value).argmax())
        y = int((mat[:, x] == value).argmax())
        rank = (int(errors[x]), owner, int(keys[y]))
        if key in examples and value == examples[key][0] and rank >= examples[key][1]:
            continue
        sample = [
            owner + 200,
            keys[y],
            errors[x],
            *times[y, :, x],
            hits[y, x],
            original,
            slip[y, x],
            n[y, x],
            n[y, x] - accepted[y, x],
            n0,
            n0 - paid0,
            price[y, x],
            peak[y, x],
        ]
        examples[key] = (value, rank, list(map(int, sample)))


def summarize(stats):
    result = {}
    for name, (total, maxima, bad, examples) in stats.items():
        result[name] = dict(
            totals=dict(total),
            peaks=maxima,
            failed_layouts=list(map(len, bad)),
            signatures=[
                hashlib.sha256(bytes(int(t in group) for t in range(4096))).hexdigest() for group in bad
            ],
            examples={k: v[2] for k, v in examples.items()},
            passed=not bad[2] and not stats["clean"][2][2],
        )
    return result


def reconcile(file, h, keys, j, sites, table, phase, base, target, old):
    head = file.read(4)
    h.update(head)
    count = struct.unpack("<I", head)[0]
    require(count <= (len(table) - 1) * len(keys), "extra splits")
    data = file.read(count * 684)
    h.update(data)
    require(len(data) == count * 684, "split data")
    available = np.ones((len(keys), len(table)), bool)
    for slot, a in enumerate(ORIGINS):
        # Two layouts in the root agree on this branch exactly when the number of
        # queries before the switch is the same at the two possible cut positions.
        used = np.zeros((8, len(table)), np.int16)
        np.cumsum(table[:, 1, a : a + 7].T, axis=0, out=used[1:])
        available &= used[LAYOUT[keys, slot] - a] == used[LAYOUT[j, slot] - a]
    require(available[:, 0].all(), "base row")
    t, d = recover(table[:, 0], base, LAYOUT[keys])
    expenses = np.tile(counts(table), (len(keys), 1, 1))
    accuracy = np.tile((table[:, 2] == target).sum(1), (len(keys), 1))
    example = table.copy()
    canonical = table[::4, :4].copy() if 288 in keys else None
    values = np.frombuffer(data, "u1").reshape(-1, 684)
    more = np.unpackbits(values[:, 4:].reshape(-1, 8, 85)[:, :, ::-1], axis=2)[:, :, ::-1].astype(bool)
    if count:
        et, ed = recover(more[:, 0], base, LAYOUT[keys])
        for i, line in enumerate(more):
            row, p = struct.unpack_from("<HH", data, 684 * i)
            require(0 < row < len(table) and p in keys, "row label")
            place = np.isin(keys, intervals(line[1], LAYOUT[p]))
            require(place.any() and not np.any(available[place, row]), "duplicate patch")
            available[place, row] = True
            which, mode = divmod(row - 1, 4)
            k = sites[which]
            timeline(line[None], np.array([k]), RULES[mode + 1], phase, label(base, LAYOUT[p]))
            require(np.array_equal(line[:2, : k + 5], table[0, :2, : k + 5]), "early patch")
            if place[-1]:
                example[row] = line
            t[place, :, row] = et[place, :, i]
            d[place, :, row] = ed[place, :, i]
            expenses[place, row] = counts(line[None])[0]
            if canonical is not None and mode == 3 and 288 in keys[place]:
                canonical[which + 1] = line[:4]
            accuracy[place, row] = (line[2] == target).sum()
    require(available.all(), "missing split")
    if canonical is not None:
        require(np.array_equal(canonical, old), "earlier single ballot trial")
    return t, d, expenses, accuracy, count, example


def verify_family(f, ref, stats, task, inputs, program, pool, old):
    models, x, unused = inputs
    phase, i = divmod(task, 20)
    alt = (i + 10) % 20
    base = x[i, :, 1] > x[i, :, 0]
    target = x[alt, :, 1] > x[alt, :, 0]
    h = hashlib.sha256()
    seen = set()
    groups = rows = expanded = 0
    check = None
    for _ in range(ref[0]):
        raw = f.read(8)
        h.update(raw)
        owner, j, n, count = struct.unpack("<4H", raw)
        require(
            owner == task and j == min(set(range(4096)) - seen) and 218 <= n <= 680, "incorrect header"
        )
        blob = f.read(680 * (4 * n + 1))
        h.update(blob)
        require(len(blob) == 680 * (4 * n + 1), "short record")
        values = np.frombuffer(blob, "u1").reshape(-1, 8, 85)
        table = np.unpackbits(values[:, :, ::-1], axis=2)[:, :, ::-1].astype(bool)
        sites = np.flatnonzero(table[0, 1])
        require(len(sites) == n, "header count")
        keys = intervals(table[0, 1], LAYOUT[j])
        require(len(keys) == count and j in keys and seen.isdisjoint(keys), "missing or duplicate layout")
        seen.update(keys.tolist())
        t, d, costs, hits, count_extra, example = reconcile(
            f, h, keys, j, sites, table, phase, base, target, old
        )
        if check is None and len(keys) > 1:
            changed = label(base, LAYOUT[keys[-1]])
            check = pool.submit(
                fixed_run,
                program,
                models[i],
                x[i],
                changed,
                x[alt],
                unused[alt],
                phase,
                np.packbits(example, bitorder="little").tobytes(),
            )
        y = label(base, LAYOUT[j])
        retained = int((table[0, 2] == target).sum())
        for mode, name in enumerate(RULES):
            index = slice(mode, len(table), 4) if mode else slice(1)
            batch = table[index]
            errors = sites if mode else np.array([-1])
            timeline(batch, errors, name, phase, y)
            if mode:
                before = np.arange(680) <= sites[:, None] + 4
                require(
                    not np.any(before & ((batch[:, 0] != table[0, 0]) | (batch[:, 1] != table[0, 1]))),
                    "leak",
                )
            gather(
                stats[name],
                name,
                i,
                keys,
                errors,
                hits[:, index],
                t[:, :, index],
                d[:, :, index],
                retained,
                costs[:, index],
                costs[0, 0],
            )
        groups += 1
        rows += len(table) + count_extra
        expanded += len(keys) * len(table)
    require(
        [groups, rows, expanded, h.hexdigest()] == ref and len(seen) == 4096 and check is not None,
        "family",
    )
    return check


def extremes(job):
    program, phase, owner, index, fault, mode, example = job
    models, x, y = fixture()
    other = (owner + 10) % 20
    truth = label(x[owner, :, 1] > x[owner, :, 0], LAYOUT[index])
    payload = b"".join(
        a.tobytes()
        for a in (
            models[owner],
            x[owner],
            truth.astype("<u8"),
            x[other],
            y[other],
            base_mask(phase, 0, 4).astype("u1"),
        )
    )
    row = subprocess.check_output([program, str(fault), str(mode - 1)], input=payload)
    require(len(row) == 680, "native single")
    data = np.unpackbits(np.frombuffer(row, "u1"), bitorder="little").astype(bool).reshape(8, 680)
    timeline(data[None], np.array([fault]), RULES[mode], phase, truth)
    time, dip = recover(data[None, 0], x[owner, :, 1] > x[owner, :, 0], LAYOUT[[index]])
    tickets = 3 * int(data[1, :676].sum()) + 2 * int(mode <= 2 and fault + 8 < 680)
    target = x[other, :, 1] > x[other, :, 0]
    require(
        time.flatten().tolist() == example[3:7]
        and (data[2] == target).sum() == example[7]
        and dip.sum() == example[9]
        and data[1].sum() == example[10]
        and data[1, 676:].sum() == example[11]
        and tickets == example[14]
        and counts(data[None])[0, 2] == example[15],
        "case detail",
    )
    return replay(
        program.parent / "target/release/libtfcd_s1.so",
        models[owner],
        x[owner],
        x[other],
        data,
        fault,
        RULES[mode],
        truth,
    )


def verify(folder, canonical, saved, workers):
    manifest = json.loads((folder / "resolve.json").read_bytes())
    protocol = sha(ROOT / "research/RESOLVE_SPLIT_PROTOCOL.md")
    archive = folder / "resolve.gz"
    parent = ROOT / "research/evidence/double-receipt.json"
    info = json.loads(parent.read_bytes())["inputs"]["groups"]["singles"]
    require(
        1 <= workers <= 8
        and manifest
        == dict(
            schema="tfcd.resolve-split-history.v1",
            protocol=protocol,
            parent=sha(parent),
            driver=sha(ROOT / "tools/resolve_split.c"),
            archive=sha(archive),
            families=manifest["families"],
        )
        and len(manifest["families"]) == 80
        and sha(canonical) == info["archive"],
        "inputs",
    )
    data = fixture()
    results = []
    direct = api = 0
    history = hashlib.sha256()
    print("Short ballot histories", finite(), flush=True)
    with (
        TemporaryDirectory() as td,
        gzip.open(archive, "rb") as f,
        gzip.open(canonical, "rb") as old,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        exe = build(Path(td))
        for phase in range(4):
            stats = {name: [Counter(), {}, [set(), set(), set()], {}] for name in RULES}
            jobs = []
            for i in range(20):
                task = 20 * phase + i
                address, _, solo = read(old, info["counts"][task], history)
                require(
                    tuple(address[0]) == (-1, -1)
                    and np.array_equal(address[1::2, 0], np.flatnonzero(solo[0, 1]))
                    and (address[1::2, 1] == -1).all(),
                    "prior ids",
                )
                fixed = np.concatenate((solo[:1, :4], solo[1::2, :4]))
                jobs.append(
                    verify_family(f, manifest["families"][task], stats, task, data, exe, pool, fixed)
                )
            for job in jobs:
                r, k = job.result()
                direct += r
                api += k
            summary = summarize(stats)
            results.append(summary)
            unique = {}
            for mode, name in enumerate(RULES[1:], 1):
                for a in summary[name]["examples"].values():
                    unique[exe, phase, a[0] - 200, a[1], a[2], mode] = a
            api += sum(pool.map(extremes, [(*key, value) for key, value in unique.items()]))
            print("Reconciled", phase, direct, api, flush=True)
        require(not f.read(1) and not old.read(1) and history.hexdigest() == info["trace"], "extra data")
    out = dict(
        schema="tfcd.resolve-split.v1",
        protocol=protocol,
        inputs=manifest,
        fields=[
            "founder",
            "layout",
            "fault",
            "r1",
            "r2",
            "r3",
            "r4",
            "hold",
            "clean_hold",
            "dips",
            "asked",
            "tail",
            "clean_asked",
            "clean_tail",
            "cost",
            "peak_write",
        ],
        layout_order=["control", "price", "either"],
        main="wait",
        panels=results,
    )
    require(out == json.loads(saved.read_bytes()), "all totals, layouts and worst cases")
    print("Verified", direct, "nonrepresentative C trajectories and", api, "issued-action API checks.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "canonical", "saved"):
        p.add_argument(arg, type=Path)
    p.add_argument("--workers", type=int, default=2)
    verify(**vars(p.parse_args()))
