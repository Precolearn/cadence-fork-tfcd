"""Rebuild each live vote from independent pre-receipt checkpoints, including modes with equal actions."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_issued_outcome import action
from check_reasons_immediate import source
from check_shared_alert_replay import calculate
from check_validity import ROOT, require, sha
from context_lock_build import build

from tfcd.artifacts import fixture
from tfcd.session import AuditSession, native

ORDER = "ABCDEFGK"
VARS = [
    "correct",
    "queries",
    "used",
    "held",
    "alerts",
    "local",
    "same_local",
    "differences",
    "repairs",
    "harm",
    "low",
    "misses",
    "dips",
    "slowest",
]
EARLY = [
    "mode",
    "queried_mode",
    "admitted_mode",
    "action",
    "query",
    "write",
    "replay",
    "shared_vote",
    "local_vote",
]
FLAGS = [
    "action",
    "query",
    "hold",
    "kept",
    "replay",
    "success",
    "paid",
    "J",
    "L",
    "local",
    "active",
    "warning",
]
RULES = ["m7", "n5", "n4"]
CONTROL = """
static REPLAY_CUE:core::sync::atomic::AtomicUsize=core::sync::atomic::AtomicUsize::new(0);
#[no_mangle]
pub extern "C" fn choose_cue(k:usize) {
    REPLAY_CUE.store(k,core::sync::atomic::Ordering::SeqCst);
}
"""


def recover(sent, truth, cuts):
    passed = []
    dips = 0
    for start, stop in zip(cuts, [*cuts[1:], 680], strict=True):
        errors = deque()
        found = 0
        slipped = False
        for i in range(start, stop):
            errors.append(int(sent[i] != truth[i]))
            if len(errors) > 20:
                errors.popleft()
            if len(errors) == 20 and sum(errors) <= 1 and not found:
                found = i + 1 - start
            if found and i + 1 - start <= 62 and sum(errors) > 1:
                slipped = True
        passed.append(found)
        dips += int(slipped)
    return passed, dips


def actor_sources(key):
    body, ctl = source(key)
    marker = "let value = self.votes(self.context, &key, fresh);"
    require(body.count(marker) == 1, "actor")
    take = """let value = if REPLAY_CUE.load(core::sync::atomic::Ordering::SeqCst) == 0 {
        self.votes(self.context, &key, fresh)
    } else {
        self.hot[self.context].votes(&key[..4])
    };"""
    return body.replace(marker, take) + CONTROL, ctl


def controls(row, arm, phase, fault, truth, table):
    sent, q, _, kept, again, right, paid, jv, lv, mode, active, alarm = row
    arrived = np.zeros(680, bool)
    last = deque(maxlen=8)
    until = -1
    useful = 0
    for t in range(680):
        signal = sum(last) >= 2
        require(signal == alarm[t] and active[t] == (useful >= 2), "time")
        choose = active[t] and (
            arm == "G" or (arm not in "AD" and signal and (arm != "E" or jv[t] != lv[t]))
        )
        require(choose == mode[t] and sent[t] == (lv[t] if choose else jv[t]), "recorded voter")
        if arm in "BD":
            ask = table[0 if arm == "B" else 2, 1, t]
        else:
            ask = t < 64 or t % 4 == phase or t <= until
        require(q[t] == ask, "adaptive schedule")
        j = t - 4
        if j < 0:
            continue
        seen = q[j] and j != fault
        arrived[j] = seen
        hit = sent[j] == truth[j]
        if seen and not hit:
            until = t + 2
        require(
            right[j] == (seen and hit)
            and kept[j] == (seen and sent[j] == again[j])
            and paid[j] == (kept[j] and hit),
            "receipt",
        )
        last.append(int(seen and not hit and (arm != "K" or kept[j])))
        useful += int(kept[j])
    require(not row[3:7, ~arrived].any(), "missing reply")
    return arrived


def verify_votes(lib, model, x, held, row, arm, arrived, replay_pair=None):
    sent, _, frozen, kept, again, _, positive, mixed, ring, mode, _, _ = row
    cue = native(lib).choose_cue
    cue.argtypes = [ct.c_size_t]
    cue.restype = None
    cue(0)
    core = AuditSession(model, library=lib, guarded=True)
    # Partition at each change to the settled state. Check even rejected returns in that interval.
    admitted = np.flatnonzero(kept).tolist()
    require(len(admitted) >= 2, "startup")
    start = 0
    reward = None
    words = None
    for n, source_tick in enumerate([*admitted, None]):
        stop = source_tick + 5 if source_tick is not None else 680
        indices = np.arange(start, stop)
        checks = indices[indices >= 4] - 4
        checks = checks[arrived[checks]]
        points = np.r_[indices, checks]
        if n < 2:
            scores = []
            for idx in points:
                trial = AuditSession(model, library=lib, guarded=True)
                if n:
                    action(trial, x[admitted[0]], None)
                scores.append(action(trial, x[idx], reward).action)
            values = 3 * np.array(scores, dtype=int)
        else:
            require(words is not None, "projection")
            values = calculate(model, words, x[points]) if len(points) else np.empty(0, dtype="u1")
        require(
            np.array_equal(values[: len(indices)] & 1, mixed[indices])
            and np.array_equal((values[: len(indices)] >> 1) & 1, ring[indices]),
            "independent votes",
        )
        if replay_pair is not None:
            for bit, candidate in enumerate(replay_pair):
                require(
                    np.array_equal((values[len(indices) :] >> bit) & 1, candidate[checks]),
                    "replayed vote pair",
                )
        which = mode[checks] & (arm != "F")
        require(
            np.array_equal((values[len(indices) :] >> which.astype(int)) & 1, again[checks]),
            "reissued voter",
        )
        if source_tick is None:
            break
        cue(int(mode[source_tick] and arm != "F"))
        commit = action(core, x[source_tick], reward)
        require(commit.action == sent[source_tick], "committed decision")
        cue(0)
        reward = bool(positive[source_tick])
        if n:
            shadow = AuditSession.restore(model, core.checkpoint(), library=lib)
            action(shadow, x[source_tick], reward)
            words = np.frombuffer(shadow.checkpoint(), "<u8", offset=64)
        start = stop
    require(np.array_equal(calculate(model, words, held) & 1, frozen), "retention")
    return len(admitted)


def decomposition(v):
    a, b, c, d = (np.array(x[:3]) for x in v[:4])
    return [x.tolist() for x in (b - a, d - a, (c - d) - (b - a), c - a)]


def compute(index, tape, ref, lib):
    move = index >= 80
    p, i = (1, 17) if move else divmod(index, 20)
    miss = 8 if index == 81 else -1
    cuts = [160, 296, 416, 560] if move else [160, 300, 420, 560]
    models, x, _ = fixture()
    held = x[(i + 10) % 20]
    z = x[i]
    truth = z[:, 1] > z[:, 0]
    for start in cuts:
        truth[start:] = ~truth[start:]
    expected = held[:, 1] > held[:, 0]
    data = np.frombuffer(tape, "u1").reshape(8, 12, 85)
    table = np.unpackbits(data[:, :, ::-1], axis=2)[:, :, ::-1].astype(bool)
    base = table[0]
    require(ref[:3] == bytes((min(index, 80), i, miss + 1)) and tape[:595] == ref[3:598], "baseline")
    signals = np.frombuffer(ref[598:], "u1")
    for col, bit in ((7, 0), (8, 1), (10, 6)):
        require(np.array_equal(base[col], (signals >> bit) & 1), "original votes")
    first = []
    summary = []
    times = []
    calls = 0
    for arm, row in zip(ORDER, table, strict=True):
        arrived = controls(row, arm, p, miss, truth, table)
        calls += verify_votes(lib, models[i], z, held, row, arm, arrived)
        sent, asked, frozen, kept, again, _, _, mj, lo, mode, _, alarm = row
        delays, slips = recover(sent, truth, cuts)
        times.append(delays)
        first.append(
            [
                int(np.flatnonzero(m)[0]) if np.any(m) else -1
                for m in (
                    mode,
                    mode & arrived,
                    mode & kept,
                    sent != base[0],
                    asked != base[1],
                    kept != base[3],
                    again != base[4],
                    mj != base[7],
                    lo != base[8],
                )
            ]
        )
        edit = sent != base[0]
        good = sent == truth
        delta = np.cumsum(np.where(edit, np.where(good, 1, -1), 0))
        summary.append(
            list(
                map(
                    int,
                    [
                        good.sum(),
                        asked.sum(),
                        kept.sum(),
                        (frozen == expected).sum(),
                        alarm.sum(),
                        mode.sum(),
                        (mode & (lo == mj)).sum(),
                        edit.sum(),
                        (edit & good).sum(),
                        (edit & ~good).sum(),
                        min(0, int(delta.min())),
                        sum(t == 0 or t > 42 for t in delays),
                        slips,
                        max(t or 681 for t in delays),
                    ],
                )
            )
        )
    mask = base[11] & (base[0] != base[8])
    score = int(2 * (mask & (base[8] == truth)).sum() - mask.sum())
    return dict(
        phase=p,
        founder=i + 200,
        missing=miss,
        shift=move,
        static=score,
        values=summary,
        first=first,
        recovery=times,
        parts=decomposition(summary),
        later=summary[1][0] - summary[0][0] - score,
    ), calls


def grouped(rows):
    table = list(zip(*(row["values"] for row in rows), strict=True))
    margins = [r["values"][0] for r in rows]

    def compare(k, sign):
        return [
            sum((v[k] - a[k]) * sign > 0 for v, a in zip(entry, margins, strict=True)) for entry in table
        ]

    totals = []
    for group in table:
        totals.append(
            [
                (min if k == 10 else max if k == 13 else sum)(column)
                for k, column in enumerate(zip(*group, strict=True))
            ]
        )
    return dict(
        n=len(rows),
        static=sum(x["static"] for x in rows),
        later=sum(x["later"] for x in rows),
        values=totals,
        parts=decomposition(totals),
        better=compare(0, 1),
        worse=compare(0, -1),
        over=compare(1, 1),
        lost=compare(3, -1),
        broken=[sum(v[10] < -1 for v in entry) for entry in table],
    )


def summary(rows):
    groups = {f"phase{i}": grouped(rows[i * 20 : (i + 1) * 20]) for i in range(4)}
    groups.update(shift=grouped([rows[80]]), normal=grouped(rows[:-1]), dispute=grouped([rows[-1]]))
    delta = [0] * 4
    criteria = {k: True for k in ("low", "queries", "retention", "deadline", "sustained")}
    for row in rows[:-1]:
        c, a = row["values"][2], row["values"][0]
        delta[row["phase"]] += c[0] - a[0]
        for key, value in zip(
            criteria, [c[10] >= -1, c[1] <= a[1], c[3] >= a[3], c[11] == 0, c[12] == 0], strict=True
        ):
            criteria[key] &= value
    criteria.update(net=sum(delta) > 0, phases=all(q >= 0 for q in delta))
    return dict(
        groups=groups, phase_gains=delta, checks=criteria, passed=all(criteria.values()), rows=rows
    )


def verify(folder, previous, report, workers):
    require(1 <= workers <= 8, "workers")
    archive = folder / "routes.gz"
    prev = ROOT / "research/evidence/shared-alert.json"
    prior = previous / "decisions.gz"
    require(sha(prior) == json.loads(prev.read_bytes())["tape"]["archive"], "prior")
    protocol = sha(ROOT / "research/CLOSED_ALERT_PROTOCOL.md")
    log = hashlib.sha256()
    panels = {}
    with (
        TemporaryDirectory() as name,
        gzip.open(prior, "rb") as old,
        gzip.open(archive, "rb") as f,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for key in RULES:
            lib = build(Path(name) / key, *actor_sources(key))
            jobs = []
            for i in range(82):
                data = f.read(8160)
                log.update(data)
                jobs.append(pool.submit(compute, i, data, old.read(1278), lib))
            rows = []
            total = 0
            for i, job in enumerate(jobs, 1):
                r, n = job.result()
                rows.append(r)
                total += n
                if i % 20 == 0 or i == 82:
                    print(key, i, total, flush=True)
            panels[key] = summary(rows)
        require(not f.read(1) and not old.read(1), "trailing data")
    info = dict(
        schema="tfcd.closed-alert-raw.v1",
        protocol=protocol,
        driver=sha(ROOT / "tools/closed_alert.c"),
        parent=sha(prev),
        archive=sha(archive),
        trace=log.hexdigest(),
        keys=RULES,
        arms=list(ORDER),
        fields=FLAGS,
    )
    result = dict(
        schema="tfcd.closed-alert.v1",
        protocol=protocol,
        tape=info,
        fields=VARS,
        first=EARLY,
        parts=["B-A", "D-A", "interaction", "C-A"],
        main="m7/C",
        panels=panels,
    )
    require(
        info == json.loads((folder / "routes.json").read_bytes())
        and result == json.loads(report.read_bytes()),
        "scores",
    )
    print("Verified 1,968 closed histories and 1,338,240 issued actions from independent projections.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "previous", "report"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    verify(**vars(p.parse_args()))
