"""Rebuild the trial without the probe. Read sealed checkpoints and enumerate rolling-window errors."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import sources
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_double_receipt import durations
from check_expiry import Host
from check_issued_outcome import action, check_ledger
from check_live_proposal import comparators, dataset
from check_surprise import previous_state
from context_lock_build import build

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession, native

FAMILIES = ["native", "dual64", "mid64", "fast64", "fastmid"]
ORIGINAL = {"mid64": "dual64", "fastmid": "fast64"}
FULL = [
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
]
FIELDS = [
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
]
MATCH = [
    "both",
    "only_old",
    "only_new",
    "same",
    "improved",
    "regressed",
    "net",
    "actions",
    "held",
    "clean_net",
]


def unobserved(folder, name):
    actor, control = sources(ORIGINAL.get(name, name))
    if name in ORIGINAL:
        before, marker, after = actor.partition("self.fast >= 1.1)")
        check(marker and marker not in after, "threshold")
        actor = before + "self.fast >= 1.01)" + after
    return build(folder / name, actor, control)


def category(state, key, point, t, last, hit):
    if not t:
        return 0
    layout = "native" if key == "native" else "dual64"
    votes, fast, slow = previous_state(state, layout, point, t, last)
    score = (-1 if hit else 1) * votes[last]
    threshold = 1.0 if slow >= 0.03 and key in ("dual64", "mid64") else 0.2
    if score <= threshold:
        return 0
    if slow < 0.03:
        return 1
    return 2 + int(fast >= 1.01) + int(fast >= 1.1)


def series(module, key, m, x, y, h, trace):
    v = Host(module, m, x, y)
    last = None
    actions = []
    bands = []
    contexts = []
    for t in range(681):
        trace.update(v.next(t, last, "timely"))
        contexts.append(v.frame[5])
        if t < 680:
            last = v.frame[11]
            check(h[t] == v.frame[10], "home")
            actions.append(int(last))
            bands.append(category(v.state() if t else None, key, x[t], t, last, last == y[t]))
    trace.update(hashlib.sha256(v.state()).digest())
    enabled = {
        "native": (1, 2, 3, 4),
        "dual64": (1, 4),
        "fast64": (1, 4),
        "mid64": (1, 3, 4),
        "fastmid": (1, 3, 4),
    }
    check(np.array_equal(np.isin(bands, enabled[key]), np.diff(contexts) != 0), "conflicts")
    return np.asarray(actions), bands


def nearest64(x, y):
    """Only past observations, even on rows 60 to 63 where the ring is not full."""
    times = np.arange(60, len(x))
    ix = times[:, None] - np.arange(1, 65)
    dist = ((x[times, None] - x[ix.clip(min=0)]) ** 2).sum(-1)
    order = np.argsort(np.where(ix >= 0, dist, np.inf), kind="stable")[:, :5]
    selected = np.take_along_axis(ix, order, axis=1)
    check((selected >= 0).all() and (selected < times[:, None]).all(), "available history")
    return y[selected].sum(1) >= 3


def verify_immediate(har, libraries, report):
    samples = read(har)[0]
    models, raw, _ = fixture()
    libs = {name: native(lib) for name, lib in libraries.items()}
    output = {}
    for start in [20200, 2027012201, 2027012301, 2027012401]:
        for world in ("fixed", "reversing"):
            rows = []
            stamp = hashlib.sha256()
            name = f"{start}/{world}"
            for i, m in enumerate(models):
                x, y, _ = dataset(samples, raw, i, start, "real", world)
                h, k = comparators(x, y)
                k64 = nearest64(x, y)
                row = [k, int((k64 == y[60:]).sum()), int((h[60:] == y[60:]).sum())]
                streams = {}
                for key, lib in libs.items():
                    act, bands = series(lib, key, m, x, y, h, stamp)
                    streams[key] = act, bands
                    baseline, reference = streams[ORIGINAL.get(key, key)]
                    first = reference.index(3) if key in ORIGINAL and 3 in reference else -1
                    allowed = (
                        [1, 2, 3, 4] if key == "native" else ([1, 3, 4] if key in ORIGINAL else [1, 4])
                    )
                    score = int((act[60:] == y[60:]).sum())
                    delta = np.flatnonzero(act != baseline)
                    row.append(
                        [
                            score,
                            sum(bands.count(k) for k in allowed),
                            *[bands.count(k) for k in range(1, 5)],
                            score - int((baseline[60:] == y[60:]).sum()),
                            len(delta),
                            first,
                            int(delta[0]) if delta.size else -1,
                        ]
                    )
                check(row == report[name]["rows"][i], name + str(i))
                rows.append(row)
            methods = {
                k: list(map(sum, zip(*(r[j + 3][:8] for r in rows), strict=True)))
                for j, k in enumerate(FAMILIES)
            }
            output[name] = dict(
                rows=rows,
                trace=stamp.hexdigest(),
                baselines=list(map(sum, zip(*(r[:3] for r in rows), strict=True))),
                methods=methods,
            )
            check(output[name] == report[name], name)
            print(name, flush=True)
    return output


def unpack(blob):
    matrix = np.frombuffer(blob, "u1").reshape(-1, 10, 85)
    data = np.unpackbits(matrix[:, :, ::-1], axis=2)[:, :, ::-1]
    band = data[:, 7:10].transpose(0, 2, 1) @ np.array([1, 2, 4], dtype="u1")
    check(band.max() <= 4 and not np.any((band != 0) & (data[:, 3] == 0)), "colors")
    return data[:, :7].astype(bool), band


def verify_trajectory(job, classify=category):
    name, lib, model, x, frozen, raw, bad = job
    table, codes = unpack(raw)
    sent, asked, held, write, again, _, paid = table[0]
    session = AuditSession(model, library=lib, guarded=True)
    first = None
    image = None
    reward = None

    def fork(point):
        if image:
            copy = AuditSession.restore(model, image, library=lib)
        else:
            copy = AuditSession(model, library=lib, guarded=True)
            if first is not None:
                action(copy, x[first], None)
        return copy, action(copy, point, reward)

    for t, point in enumerate(x):
        _, obs = fork(point)
        check(obs.action == sent[t], "actual")
        j = t - 4
        if j < 0 or not asked[j] or j == bad:
            continue
        _, obs = fork(x[j])
        check(obs.action == again[j] and write[j] == (sent[j] == obs.action), "kept")
        if write[j]:
            actual = action(session, x[j], reward)
            check(actual.action == sent[j], "issued")
            reward = bool(paid[j])
            if first is None:
                first = j
            else:
                image = session.checkpoint()
            wire = image[64:] if image else None  # AuditSession prefixes two digests.
            band = classify(wire, name, x[j], session.next_tick - 1, actual.action, reward)
            check(band == codes[0, j], "wire decision")
    machine, end = fork(frozen[0])
    prior = machine.checkpoint()
    check(
        [machine.recall(p, end.context) for p in frozen] == held.tolist()
        and machine.checkpoint() == prior,
        "holdout",
    )
    return 1


def inspect(raw, i, phase, y, target):
    paths, bands = unpack(raw)
    sites, _, _, _ = check_ledger(paths, y, phase, i, "matched")
    issued, query, hold, used = paths.transpose(1, 0, 2)[:4]
    success = issued == y
    times, drops, _ = durations(success)
    missed = (times == 0) | (times > 42)
    failed = missed | (drops != 0)
    totals = (hold == target).sum(axis=1)
    loss = totals[0] - totals
    bad = failed.any(axis=1) | (loss > 0)

    def section(a):
        counts = np.bincount(bands[a].ravel(), minlength=5)[1:]
        return [
            len(sites[a]),
            int(success[a].sum()),
            int(query[a].sum()),
            int(used[a].sum()),
            int(totals[a].sum()),
            int(missed[a].any(1).sum()),
            int((drops[a] > 0).sum()),
            int((loss[a] > 0).sum()),
            *counts.tolist(),
        ]

    first = int(np.argmax(bad)) if bad.any() else int(np.argmax(np.where(times == 0, 681, times).max(1)))
    second = first if first else 1 + int(np.argmax(loss[1:]))
    out = dict(
        clean=section([0]),
        fault=section(slice(1, None)),
        robust=int((~missed.any(axis=0)).sum()),
        sustained=int((~failed.any(axis=0)).sum()),
        slowest=int(times.max()),
        never=int((times == 0).sum()),
        loss=int(loss.max()),
        low_site=int(sites[loss.argmax()]),
        failed=int(bad.sum()),
        example=[
            int(sites[first]),
            *times[first].tolist(),
            *(drops[first] != 0).astype(int).tolist(),
            int(totals[first]),
        ],
        early=times[0].tolist(),
        trace=hashlib.sha256(raw).hexdigest(),
    )
    by_site = {
        int(t): (bool(bad[j]), int(success[j].sum()), np.packbits(issued[j]), int(totals[j]))
        for j, t in enumerate(sites)
    }
    return out, by_site, [(raw[850 * r : 850 * (r + 1)], int(sites[r])) for r in (0, second)]


def compare(a, b):
    common = a.keys() & b.keys() - {-1}
    stats = [
        len(common),
        len(a.keys() - b.keys()),
        len(b.keys() - a.keys()),
        0,
        0,
        0,
        0,
        0,
        0,
        b[-1][1] - a[-1][1],
    ]
    for site in common:
        old, new = a[site], b[site]
        stats[3 if old[0] == new[0] else (4 if old[0] else 5)] += 1
        stats[6] += new[1] - old[1]
        stats[7] += sum(int(n).bit_count() for n in (old[2] ^ new[2]))
        stats[8] += new[3] - old[3]
    return stats


def verify(har, folder, result, workers):
    check(1 <= workers <= 8, "workers")
    tape = json.loads((folder / "impulse.json").read_bytes())
    models, x, y = fixture()
    trace = hashlib.sha256()
    panels = {}
    paired = {}
    previous = {}
    sizes = {}
    count = 0
    with TemporaryDirectory() as out:
        libs = {key: unobserved(Path(out), key) for key in FAMILIES}
        full = verify_immediate(har, libs, result["full"])
        with (
            gzip.open(folder / "impulse.gz", "rb") as stream,
            ProcessPoolExecutor(max_workers=workers) as pool,
        ):
            for key in FAMILIES:
                for phase in range(4):
                    label = f"{key}/{phase}"
                    sizes[label] = []
                    rows = []
                    comparisons = []
                    jobs = []
                    for i in range(20):
                        first = stream.read(850)
                        n = np.unpackbits(np.frombuffer(first[85:170], "u1")).sum()
                        raw = first + stream.read(850 * int(n))
                        sizes[label].append(int(n))
                        trace.update(raw)
                        hold = x[(i + 10) % 20]
                        target = (hold[:, 1] > hold[:, 0]).astype(int)
                        row, group, tests = inspect(raw, i, phase, y[i], target)
                        check(row == result["delayed"][label]["rows"][i], label + str(i))
                        rows.append(row)
                        for block, bad in tests:
                            jobs.append(
                                pool.submit(
                                    verify_trajectory, (key, libs[key], models[i], x[i], hold, block, bad)
                                )
                            )
                        if key in ORIGINAL:
                            comparisons.append(compare(previous.pop((ORIGINAL[key], phase, i)), group))
                        elif key in ORIGINAL.values():
                            previous[key, phase, i] = group
                    count += sum(j.result() for j in jobs)
                    if comparisons:
                        paired[label] = list(map(sum, zip(*comparisons, strict=True)))
                    totals = {}
                    for k in ("fault", "clean"):
                        totals[k] = list(map(sum, zip(*(r[k] for r in rows), strict=True)))
                    for k in ("robust", "sustained", "slowest", "never", "loss", "failed"):
                        func = max if k in ("slowest", "loss") else sum
                        totals[k] = func(r[k] for r in rows)
                    panels[label] = dict(
                        **totals,
                        passed=all(r["sustained"] == 4 and r["loss"] == 0 for r in rows),
                        rows=rows,
                    )
                    check(panels[label] == result["delayed"][label], label)
                    print(label, count, flush=True)
            check(not stream.read(1) and not previous and count == 800, "completion")
    protocol = digest(ROOT / "research/IMPULSE_LIMIT_PROTOCOL.md")
    parent = digest(ROOT / "research/evidence/issued-outcome.json")
    check(
        tape
        == dict(
            schema="tfcd.impulse-tape.v1",
            protocol=protocol,
            parent=parent,
            driver=digest(ROOT / "tools/impulse_limit.c"),
            trace=trace.hexdigest(),
            archive=digest(folder / "impulse.gz"),
            counts=sizes,
        ),
        "tape",
    )
    gates = {}
    for k in FAMILIES:
        a = sum(int(v["methods"][k][0] >= v["baselines"][0]) for v in full.values())
        b = sum(int(v["passed"]) for name, v in panels.items() if name.split("/")[0] == k)
        gates[k] = [a, b, a == 8 and b == 4]
    check(
        result
        == dict(
            schema="tfcd.impulse-limit.v1",
            protocol=protocol,
            parent=parent,
            har=digest(har),
            tape=tape,
            fields=FIELDS,
            direct=FULL,
            pairs=MATCH,
            order=FAMILIES,
            delayed=panels,
            matched=paired,
            full=full,
            gates=gates,
        ),
        "report",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    verify(opt.har, opt.folder, json.loads(opt.report.read_bytes()), opt.workers)
    print(
        "Verified sealed checkpoint controls, adaptive schedules and 800 independent delayed API replays."
    )
