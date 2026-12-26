"""Independently audit the issue clock, informational prefixes, state replay and effect counts."""

import ctypes as ct
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_issued_outcome import action
from check_search_reward import altered
from check_shared_alert_replay import calculate
from check_validity import ROOT, require, sha
from context_lock_build import build

from tfcd.artifacts import fixture
from tfcd.session import AuditSession, native

ENDS = [42, 1, 5, 20, 100]


def random(phase, owner, offset=0):
    return np.random.Generator(np.random.PCG64([271226 + offset, phase, owner]))


def scenario(number, features):
    p, r = divmod(number, 80)
    i, w = divmod(r, 4)
    rng = random(p, i)
    flip = rng.integers(0, 100, 680) == 0
    ramp = rng.integers(0, 24, 680)
    t = np.arange(680)
    origin = [160, 300, 420, 560]
    if w:
        for start in origin:
            skips = np.zeros(680, int) if w != 3 else ramp
            flip ^= (t - skips >= start) & ((w != 2) | (t < start + 12))
    y = (features[i, :, 1] > features[i, :, 0]) ^ flip
    slots = random(p, i, 1).integers(0, 30, 16) + np.arange(96, 576, 30)
    return p, i, y.tolist(), [*map(int, slots), *origin, *[v + 12 for v in origin]]


def record(data, t):
    checked = [j for j in range(t - 36, t - 4) if data[j] & 2]
    errors = [j for j in checked if not data[j + 4] & 64]
    n = sum(j >= t - 12 for j in errors)
    q = sum(j >= t - 12 for j in checked)
    a = (data[t] >> 3) % 2
    b = (data[t] >> 4) % 2
    cell = int(f"{min(2, n):02b}{int(len(errors) >= 3)}{a ^ b}{int(q >= 4)}", 2)
    return [
        t,
        a,
        b,
        q,
        n,
        len(errors),
        sum(bool(v & 2) for v in data[t - 4 : t]),
        sum(bool(v & 2) for v in data[:t]),
        sum(bool(v & 32) for v in data[:t]),
        int(n >= 2),
        cell,
    ]


def api(lib, model, z, data):
    choose = native(lib).choose_cue
    choose.argtypes = [ct.c_size_t]
    choose.restype = None
    choose(0)
    live = AuditSession(model, library=lib, guarded=True)
    last = None
    admitted = []
    words = None

    def pair(j):
        if words is not None:
            return int(calculate(model, words, z[j : j + 1])[0]) & 3
        stage = AuditSession(model, library=lib, guarded=True)
        if admitted:
            action(stage, z[admitted[0]], None)
        return 3 * action(stage, z[j], last).action

    for t, v in enumerate(data):
        require((v >> 3) & 3 == pair(t), "fork votes")
        j = t - 4
        if j < 0 or not data[j] & 2:
            continue
        mode = (data[j] >> 2) & 1
        require(pair(j) >> mode & 1 == v >> 7, "replay vote")
        if v & 32:
            choose(mode)
            require(action(live, z[j], last).action == data[j] & 1, "accepted voter")
            choose(0)
            last = bool(v & 64)
            admitted.append(j)
            if len(admitted) > 1:
                clone = AuditSession.restore(model, live.checkpoint(), library=lib)
                action(clone, z[j], last)
                words = np.frombuffer(clone.checkpoint(), "<u8", offset=64)
    return len(admitted)


def clock(stream, start, phase, truth, initial, action_len, override):
    used, left, until = initial
    for t in range(start, len(stream)):
        v = stream[t]
        mode = t < start + action_len
        required = t < 676 and (t < 64 or t % 4 == phase)
        left -= int(required)
        ask = required or (t < 676 and t <= until and 248 - used > left)
        if override is not None:
            ask = bool(override[t - start] & 2)
        used += ask
        require(used + left <= 248 and (ask or not required), "expenditure")
        require((v & 7) == ((v >> (3 + int(mode))) & 1) + 2 * ask + 4 * mode, "issue")
        if t < 4 or not stream[t - 4] & 2:
            require(v < 32, "fabricated answer")
            continue
        sent = stream[t - 4] & 1
        hit = sent == truth[t - 4]
        if not hit:
            until = t + 2
        require(bool(v & 64) == hit and bool(v & 32) == (v >> 7 == sent), "arrival and eligibility")
    return used, left, until


def unpack(data):
    return np.frombuffer(data, "u1").reshape(5, 100)


def measures(matrix, truth):
    correct = (matrix % 2 == np.array(truth)).cumsum(1)
    low = np.minimum.accumulate(correct - correct[0], axis=1)
    bought = ((matrix // 2) % 2).cumsum(1)
    done = ((matrix // 32) % 2).cumsum(1)
    results = []
    for h in ENDS:
        hits = correct[:, h - 1]
        q = bought[:, h - 1]
        open_count = q - bought[:, h - 5] if h >= 5 else q
        results.append(
            np.stack(
                (
                    hits,
                    q,
                    done[:, h - 1],
                    open_count,
                    np.minimum(low[:, h - 1], 0),
                    hits * 4 - q - (hits[0] * 4 - q[0]),
                ),
                axis=-1,
            )
        )
    return np.array(results, dtype="<i2")


def one(lib, k, data):
    models, x, _ = fixture()
    p, i, y, slots = scenario(k, x)
    baseline = data[:680]
    require(len(data) == 12680, "record size")
    memo = {}
    init = 0, 217, -1
    last = 0
    for s in sorted({*slots, 680}):
        init = clock(baseline[:s], last, p, y, init, 0, None)
        memo[s] = init
        last = s
    past = []
    effects = []
    for j, s in enumerate(slots):
        past.append([record(baseline, s), record(baseline, s - 32)])
        blob = data[680 + j * 500 : 680 + (j + 1) * 500]
        paths = [blob[b : b + 100] for b in range(0, 500, 100)]
        require(paths[0] == baseline[s : s + 100], "untreated")
        for a, v in enumerate(paths):
            require((v[0] & 24) == (baseline[s] & 24), "same input")
            clock(
                baseline[:s] + v,
                s,
                p,
                y,
                memo[s],
                (0, 1, 20, 20, 0)[a],
                paths[0] if a == 3 else paths[2] if a == 4 else None,
            )
            require(all((v[u] & 2) == (baseline[s + u] & 2) for u in range(5)), "query anticipation")
        z = measures(unpack(blob), y[s : s + 100])
        z[1, :, 3] += sum(bool(v & 2) for v in baseline[s - 3 : s])
        effects.append(z)
    writes = 0
    if k % 4 == (p + i) % 4:
        j = (11 * i + 7 * p) % 24
        a = (i + p) % 5
        point = 680 + j * 500 + a * 100
        writes = api(lib, models[i], x[i], baseline[: slots[j]] + data[point : point + 100])
    return past, effects, writes


def audit(folder, workers):
    require(1 <= workers <= 8, "workers")
    meta = json.loads((folder / "forks.json").read_bytes())
    tape = folder / "forks.gz"
    versions = []
    stamp = hashlib.sha256()
    committed = 0
    with (
        TemporaryDirectory() as dest,
        gzip.open(tape, "rb") as f,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for key in ["N", "T"]:
            lib = build(Path(dest) / key, *altered(key))
            jobs = []
            previous = None
            for k in range(320):
                b = f.read(12680)
                stamp.update(b)
                if k % 4:
                    require(b[:160] == previous[:160], "paired starts")
                if k % 4 == 2:
                    require(b[:172] == previous[:172], "short pulse")
                previous = b
                jobs.append(pool.submit(one, lib, k, b))
            observed = []
            effects = []
            for k, job in enumerate(jobs, 1):
                o, g, n = job.result()
                observed.append(o)
                effects.append(g)
                committed += n
                if k % 80 == 0:
                    print(key, k, committed, flush=True)
            v = np.array(observed, "<i2")
            for k in range(0, 320, 4):
                require(
                    (v[k : k + 4, 16] == v[k, 16]).all() and (v[k + 1, 20] == v[k + 2, 20]).all(),
                    "public state",
                )
            versions.append((v, np.array(effects, "<i2")))
        require(not f.read(1), "suffix")
    expected = dict(
        schema="tfcd.fork-forecast-raw.v1",
        protocol=sha(ROOT / "research/FORK_FORECAST_PROTOCOL.md"),
        driver=sha(ROOT / "tools/fork_forecast.c"),
        parent=sha(ROOT / "research/evidence/search-reward.json"),
        trace=stamp.hexdigest(),
        archive=sha(tape),
    )
    require(meta == expected, "metadata")
    return versions, expected
