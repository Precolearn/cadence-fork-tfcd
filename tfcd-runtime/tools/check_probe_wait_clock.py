"""Replay delayed checks from a scalar clock and compare unchanged forks byte for byte."""

import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_fork_clock import api, clock, measures, random, record, scenario
from check_search_reward import altered
from check_validity import ROOT, require, sha
from context_lock_build import build

from tfcd.artifacts import fixture


def trial(batch, k, x):
    p, i, y, slots = scenario(k, x)
    if not batch:
        return p, i, y, slots
    r = random(p, i, 10000)
    noise = r.integers(100, size=680) == 0
    delay = r.integers(24, size=680)
    truth = (x[i, :, 1] > x[i, :, 0]) ^ noise
    w = k % 4
    for j in range(680):
        for t in slots[16:20]:
            if (
                (w == 1 and j >= t)
                or (w == 2 and j in range(t, t + 12))
                or (w == 3 and j >= t + delay[j])
            ):
                truth[j] = not truth[j]
    offsets = random(p, i, 10001).integers(0, 30, 16)
    return p, i, truth.tolist(), [96 + 30 * n + int(a) for n, a in enumerate(offsets)] + slots[16:]


def replay(baseline, paths, s, p, y, initial):
    require(paths[0] == baseline[s : s + 100], "same path")
    start = baseline[:s]
    for a, v in enumerate(paths):
        stream = start + v
        require((v[0] & 24) == (baseline[s] & 24), "initial votes")
        used, left, until = initial
        if a in (2, 3, 4, 6, 7):
            until = max(until, s)
            require(v[:5] == paths[2][:5], "no early use")
        if a == 5:
            require(v[:5] == paths[0][:5], "no early passive use")
        miss = [j for j in range(s - 3, s + 1) if stream[j] & 2 and not stream[j + 4] & 64]
        bad = s in miss
        if a == 4:
            require(v == paths[3 if bad else 2], "failed probe")
        if a == 5:
            require(v == paths[3 if bad else 0], "scheduled")
        if a == 7:
            require(v == paths[3 if bad and len(miss) > 1 else 2], "double")
        initial_turns = 5 if a == 1 else 0
        after = clock(stream[: s + 5], s, p, y, (used, left, until), initial_turns, None)
        later = [0, 15, 0, 20, 20 * bad, 20 * bad, int(bad), 20 * (bad and len(miss) > 1)][a]
        clock(stream, s + 5, p, y, after, later, None)


def read_one(lib, batch, k, data, old):
    models, x, _ = fixture()
    p, i, y, slots = trial(batch, k, x)
    base = data[:680]
    require(len(data) == 19880, "complete trajectory")
    memo = {}
    state = (0, 217, -1)
    last = 0
    for t in sorted({*slots, 680}):
        state = clock(base[:t], last, p, y, state, 0, None)
        memo[t] = state
        last = t
    if old:
        require(old[:680] == base, "recomputed baseline")
    known = []
    values = []
    branches = []
    for j, s in enumerate(slots):
        pts = data[680 + 800 * j : 1480 + 800 * j]
        paths = [pts[u : u + 100] for u in range(0, 800, 100)]
        if old:
            a = 680 + 500 * j
            require(paths[0] == old[a : a + 100] and paths[1] == old[a + 200 : a + 300], "original A C")
        replay(base, paths, s, p, y, memo[s])
        known.append(record(base, s))
        observed = np.frombuffer(pts, "u1").reshape(8, 100)
        z = measures(observed, y[s : s + 100])
        z[1, :, 3] += sum(bool(v & 2) for v in base[s - 3 : s])
        values.append(z)
        branches.append(observed)
    writes = 0
    if k % 4 == (i + p + batch) % 4:
        j = (19 * i + 5 * p + batch) % 24
        a = (i + 3 * p + 4 * batch) % 8
        writes = api(lib, models[i], x[i], base[: slots[j]] + branches[j][a].tobytes())
    return known, values, branches, writes


def audit(folder, parent, workers):
    require(1 <= workers <= 8, "workers")
    meta = json.loads((folder / "probes.json").read_bytes())
    expected = json.loads((ROOT / "research/evidence/fork-forecast-lock.json").read_bytes())
    require(sha(parent / "forks.gz") == expected["tape"]["archive"], "prior records")
    tape = folder / "probes.gz"
    trace = hashlib.sha256()
    cases = []
    writes = 0
    with (
        TemporaryDirectory() as d,
        gzip.open(tape, "rb") as f,
        gzip.open(parent / "forks.gz", "rb") as old,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        lib = build(Path(d) / "controlled", *altered("N"))
        for batch in [0, 1]:
            jobs = []
            prev = None
            for k in range(320):
                b = f.read(19880)
                trace.update(b)
                if k % 4:
                    require(b[:160] == prev[:160], "start")
                if k % 4 == 2:
                    require(b[:172] == prev[:172], "short")
                jobs.append(pool.submit(read_one, lib, batch, k, b, None if batch else old.read(12680)))
                prev = b
            observed = []
            effects = []
            branches = []
            for k, job in enumerate(jobs, 1):
                o, g, m, n = job.result()
                observed.append(o)
                effects.append(g)
                branches.append(m)
                writes += n
                if k % 80 == 0:
                    print(batch, k, writes, flush=True)
            v = np.array(observed, "<i2")
            for k in range(0, 320, 4):
                require(
                    (v[k : k + 4, 16] == v[k, 16]).all() and (v[k + 1, 20] == v[k + 2, 20]).all(),
                    "equal prefixes",
                )
            cases.append((v, np.array(effects, "<i2"), np.array(branches, "u1")))
        require(not f.read(1), "end")
    require(meta["archive"] == sha(tape) and meta["trace"] == trace.hexdigest(), "tape hash")
    require(
        meta["protocol"] == sha(ROOT / "research/PROBE_WAIT_PROTOCOL.md")
        and meta["prior"] == sha(ROOT / "research/evidence/fork-forecast-lock.json")
        and meta["parent"] == sha(ROOT / "research/evidence/fork-forecast.json"),
        "inputs",
    )
    return cases, meta
