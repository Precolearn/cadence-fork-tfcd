"""Independently assign each confirmed observation its actual arrival and training time."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_confirmed import step_on_point
from check_single_fault import base_mask, first_hit, get_path
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture
from tfcd.session import AuditSession

NAMES = ("single", "wait", "alert", "drop", "ignore")
WIDTH = 680


def read_block(file, stamp, count):
    b = file.read(WIDTH * (1 + 4 * count))
    require(len(b) == WIDTH * (1 + 4 * count), "truncated decision history")
    stamp.update(b)
    values = np.frombuffer(b, dtype="u1").reshape(-1, 8, 85)
    return np.unpackbits(values[:, :, ::-1], axis=-1)[:, :, ::-1].astype(bool)


def timeline(block, where, mode, phase, truth):
    actions, asked, _, used, declared, b0, b1, b2 = block.transpose(1, 0, 2)
    trigger = np.zeros_like(actions)
    signal = asked & (actions != truth)
    time = np.arange(680)
    at = np.broadcast_to(time + 4, asked.shape).copy()
    if mode != "clean":
        ix = np.arange(len(where))
        signal[ix, where] = mode in ("alert", "drop")
        if mode in ("wait", "alert"):
            # No newer observation is processed before the earlier one.
            lag = where + 8
            at = np.where(time >= where[:, None], np.maximum(at, lag[:, None]), at)
            arrived = (lag < 680) & (actions[ix, where] != truth[where])
            trigger[ix[arrived], lag[arrived]] = True
        else:
            at[ix, where] = 680
    trigger[:, 4:] |= signal[:, :-4]
    expected = np.broadcast_to(base_mask(phase, 0, 4), asked.shape).copy()
    expected[:, 1:] |= trigger[:, :-1]
    expected[:, 2:] |= trigger[:, :-2]
    require(
        np.array_equal(trigger, declared) and np.array_equal(asked, expected), "return and burst timing"
    )
    require(np.array_equal(used, asked & (at < 680)), "expired or skipped")
    applied = np.zeros(asked.shape, np.int16)
    i, t = np.nonzero(used)
    np.add.at(applied, (i, at[i, t]), 1)
    require(np.array_equal(applied, b0.astype(int) + 2 * b1 + 4 * b2), "application times")
    debt = np.zeros(asked.shape, np.int16)
    if mode in ("wait", "alert"):
        outstanding = asked & (at > time + 4) & (time < 676)
        i, t = np.nonzero(outstanding)
        debt[i, t + 4] += 1
        late = at[i, t] < 680
        np.add.at(debt, (i[late], at[i[late], t[late]]), -1)
    return applied, debt.cumsum(axis=1)


def replay(job):
    name, lib, index, model, x, y, other, packed = job
    actions, _, frozen, used, _, a, b, c = np.unpackbits(np.frombuffer(packed, "u1")).reshape(8, 680)
    schedule = a + 2 * b + 4 * c
    committed = np.flatnonzero(used).tolist()
    core = AuditSession(model, library=lib, guarded=True)
    n = 0
    prev = None

    def disposable():
        if n >= 2:
            return AuditSession.restore(model, core.checkpoint(), library=lib)
        alt = AuditSession(model, library=lib, guarded=True)
        if n:
            step_on_point(alt, x[committed[0]], None)
        return alt

    for t in range(680):
        choice = step_on_point(disposable(), x[t], prev)
        require(choice.action == actions[t], f"{name} founder {index} at {t}")
        for _ in range(schedule[t]):
            j = committed[n]
            require(j + 4 <= t <= j + 8, "arrival")
            step_on_point(core, x[j], prev)
            prev = int(y[j])
            n += 1
    require(n == len(committed), "unsettled before readout")
    end = disposable()
    k = step_on_point(end, other[0], prev).context
    old = end.checkpoint()
    require(
        [end.recall(z, k) for z in other] == frozen.tolist() and old == end.checkpoint(), "frozen readout"
    )
    return 1


def dips(right):
    slips = np.zeros(len(right), int)
    for t in (160, 300, 420, 560):
        ok = np.lib.stride_tricks.sliding_window_view(right[:, t : t + 62], 20, axis=1).sum(axis=-1) > 18
        slips += np.any(np.maximum.accumulate(ok, axis=1) & ~ok, axis=1)
    return slips


def validate(fresh, old, labels, expected, phase, index, bind, acc):
    sites = np.flatnonzero(old[0, 1])
    root = fresh[0]
    require(np.array_equal(root[:3], old[0]), "parent")
    timeline(fresh[:1], None, "clean", phase, labels)
    bind("clean", root)
    original = int((root[2] == expected).sum())
    when = first_hit((root[0] == labels)[None, :])[0]
    require(min(when) >= 20 and max(when) <= 42, "late root")
    for policy, mode in enumerate(NAMES):
        values, peaks, proofs, hashes, safe = acc[mode]
        scratch = old[1:] if not policy else fresh[policy::4]
        act, ask, mem = scratch[:, :3].transpose(1, 0, 2)
        valid = act == labels
        recovery = first_hit(valid)
        score = (mem == expected).sum(axis=1)
        missed = (recovery > 42) | (recovery == 0)
        safe.append(int((~missed.any(0)).sum()))
        sessions = len(sites)
        near = np.arange(680) <= sites[:, None] + 4
        require(not np.any(near & ((act != root[0]) | (ask != root[1]))), "pre-dispute")
        if policy:
            counts, debt = timeline(scratch, sites, mode, phase, labels)
            same = (scratch[:, 3] == root[3]).all(1)
            require(np.all(mem[same] == root[2]), "changed answers with identical history")
            peak = counts.max(1)
            if mode in ("wait", "alert"):
                settled = sites + 8
                stable = (ask == root[1]).all(1) & (settled < 680)
                later = np.arange(680) > settled[:, None]
                require(
                    not np.any(stable[:, None] & later & (act != root[0])),
                    "persisting change after catch-up",
                )
            selected = {
                0,
                sessions - 1,
                int(np.where(sites < 676)[0][-1]),
                int(np.searchsorted(sites, 160)),
                int(np.searchsorted(sites, 300)),
            }
            for v in (missed.any(1), score < original, ask.sum(1) == ask.sum(1).max()):
                if v.any():
                    selected.add(int(v.argmax()))
            for j in sorted(selected):
                bind(mode, scratch[j])
        else:
            counts = ask.astype(int)
            debt = np.zeros_like(ask, int)
            same = sites >= 676
            peak = np.ones(sessions, int)
        changed = act != root[0]
        late = np.arange(680) >= sites[:, None] + 9
        immediate = (changed & ~late).any(1)
        extended = (changed & late).any(1)
        checks = ask.sum(1)
        prices = checks.copy()
        if policy:
            prices *= 2
            if mode in ("wait", "alert"):
                prices += sites <= 675
        schedule = (ask != root[1]).any(1)
        slide = dips(valid)
        lost = original - score
        faults = missed.any(1) | (lost > 0)
        exceed = prices > len(sites) * 3
        for row in np.flatnonzero(exceed | faults):
            path = [
                int(sites[row]),
                *recovery[row].tolist(),
                int(score[row]),
                int(checks[row]),
                int(prices[row]),
                int(debt[row, -1]),
                int(peak[row]),
                int(changed[row].any()),
                int(immediate[row]),
                int(extended[row]),
                int(schedule[row]),
                int(same[row]),
                int(slide[row]),
            ]
            proofs.append([index, *path])
        matrix = np.stack(
            [
                sites,
                *recovery.T,
                score,
                checks,
                prices,
                debt[:, -1],
                peak,
                changed.any(1),
                immediate,
                extended,
                schedule,
                same,
                slide,
            ],
            axis=1,
        )
        hashes.update(matrix.astype("<i4").tobytes())
        values.update(
            positions=sessions,
            tickets=int(prices.sum()),
            asked=int(checks.sum()),
            unreturned=int(ask[:, -4:].sum()),
            held=int(debt[:, -1].sum()),
            waiting=int(np.count_nonzero(debt[:, -1])),
            changed=int(changed.any(1).sum()),
            asked_changed=int(schedule.sum()),
            early_changed=int(immediate.sum()),
            late_changed=int(extended.sum()),
            misses=int(missed.sum()),
            late_cases=int(missed.any(1).sum()),
            no_recovery=int((recovery == 0).sum()),
            hold_loss=int((lost > 0).sum()),
            lost_answers=int(lost[lost > 0].sum()),
            harm=int(faults.sum()),
            both=int((missed.any(1) & (lost > 0)).sum()),
            over=int(exceed.sum()),
            slips=int(slide.sum()),
            same_queries_harm=int(faults[~schedule].sum()),
            same_used_loss=int((lost[same] > 0).sum()),
        )
        for k, v in dict(
            cost=prices.max(),
            asked=checks.max(),
            batch=peak.max(),
            pending=debt.max(),
            delay=recovery.max(),
            drop=lost.max(),
            more=prices.max() - 3 * sessions,
        ).items():
            peaks[k] = max(peaks[k], int(v))
    return [*when.tolist(), original, len(sites), int(dips((root[0] == labels)[None, :])[0])]


def reconstruct(before, after, phase, old_sha, new_sha, models, raw, truth, lib, pool):
    acc = {s: (Counter(), Counter(), [], hashlib.sha256(), []) for s in NAMES}
    base = []
    jobs = []
    for i in range(20):
        root = get_path(before, old_sha)
        count = int(root[1].sum())
        trees = np.stack([root] + [get_path(before, old_sha) for _ in range(count)])
        records = read_block(after, new_sha, count)
        hold = raw[(i + 10) % 20]

        def submit(name, bits, i=i, hold=hold):
            job = (name, lib, i, models[i], raw[i], truth[i], hold, np.packbits(bits).tobytes())
            jobs.append(pool.submit(replay, job))

        base.append(validate(records, trees, truth[i], hold[:, 1] > hold[:, 0], phase, i, submit, acc))
    policies = {}
    for name, (values, peaks, examples, receipt, ok) in acc.items():
        sample = {}
        if examples:

            def extremes(r):
                return -max(v or 681 for v in r[2:6]), r[1], r[0]

            sample = dict(
                first=min(examples, key=lambda r: (r[1], r[0])), slow=min(examples, key=extremes)
            )
        policies[name] = dict(
            totals=dict(values),
            peak=dict(peaks),
            examples=sample,
            trace=receipt.hexdigest(),
            safe=sum(ok),
            ok=not examples,
        )
    runs = sum(job.result() for job in jobs)
    total = sum(v[5] for v in base)
    return dict(
        base=base, single_positions=total, raw_votes=2 * total, upfront=3 * total, policies=policies
    ), runs


def verify(source, folder, saved, workers):
    report = json.loads(saved.read_bytes())
    source_sha = hashlib.sha256()
    capture = hashlib.sha256()
    models, x, y = fixture()
    truth = x[:, :, 1] > x[:, :, 0]
    truth[:, 160:300] ^= True
    truth[:, 420:560] ^= True
    require(np.array_equal(y, truth), "labels")
    reviewed = 0
    panels = {}
    with (
        TemporaryDirectory() as td,
        gzip.open(source, "rb") as old,
        gzip.open(folder / "delayed.gz", "rb") as archive,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for _ in range(420):
            m = get_path(old, source_sha)
            block = old.read(255 * int(m[1].sum()))
            require(len(block) == 255 * int(m[1].sum()), "short parent")
            source_sha.update(block)
        for name in ("native", "dual64"):
            lib = compile_variant(Path(td), name)
            for phase in range(4):
                tag = name + "/" + str(phase)
                item, done = reconstruct(
                    old, archive, phase, source_sha, capture, models, x, truth, lib, pool
                )
                for k, row in item["policies"].items():
                    require(report["panels"][tag]["policies"][k] == row, tag + "/" + k)
                panels[tag] = item
                reviewed += done
                print("Verified", tag, done, flush=True)
        require(not old.read(1) and not archive.read(1), "extra records")
    parent = ROOT / "research/evidence/single-fault.json"
    plan = sha(ROOT / "research/DISPUTE_DELAY_PROTOCOL.md")
    total = sum(row["single_positions"] for row in panels.values())
    stamp = dict(
        protocol=plan,
        parent=sha(parent),
        driver=sha(ROOT / "tools/single_fault.c"),
        program=sha(ROOT / "tools/dispute_delay.c"),
        paths=4 * total + 160,
        trace=capture.hexdigest(),
        archive=sha(folder / "delayed.gz"),
    )
    require(stamp == json.loads((folder / "dispute.json").read_bytes()), "build input")
    require(source_sha.hexdigest() == json.loads(parent.read_bytes())["trace"], "source trace")
    require(
        report
        == dict(
            schema="tfcd.dispute-delay.v1",
            protocol=plan,
            inputs=stamp,
            parent=source_sha.hexdigest(),
            panels=panels,
            fields=[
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
            ],
            main="wait",
        ),
        "summary",
    )
    print("All conflict positions and", reviewed, "independent native replays verified.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "folder", "saved"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    verify(args.source, args.folder, args.saved, args.workers)
