"""Independently decode the rehearsal-free native day. There is no physical clock here."""

import argparse
import hashlib
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
from check_validity import ROOT, require, sha
from fault_eval import save

from tfcd.artifacts import fixture
from tfcd.session import AuditSession

PLAN = "42f2849647475c2bf7c02b246127d160da1ebe5ee2ae0dc2245dd92b34fbf62d"
HOUR = 3_600_000
PERIOD = 1_000_000
CUTS = (160, 300, 420, 560, 680)


def resume(model, wire):
    body = hashlib.sha256(model.tobytes()).digest() + wire
    payload = hashlib.sha256(body).digest() + body
    state = AuditSession.restore(model, payload)
    require(state.checkpoint() == payload and state.write_filter[0], "round-trip")
    return state


def check_prefix(state, step, inputs, labels, trace):
    require(state.next_tick == step, "restored tick")
    require(state.last_stamp_ns == (1 + (step - 1) * PERIOD + 10 if step else 0), "restored stamp")
    if step:
        require(state.last_action == trace[step - 1] & 1, "restored vote")
    for t in range(step, min(step + 680, len(trace))):
        due = 1 + t * PERIOD
        reward = bool(state.last_action == labels[(t - 1) % 680]) if t else None
        c = state.observe(inputs[t % 680], reward, release_ns=due, entered_ns=due, stamp_ns=due + 10)
        actual = (c.action, int(c.local), c.mode, c.context)
        code = int(trace[t])
        require(
            actual == (code & 1, (code >> 1) & 1, (code >> 2) & 3, code >> 4) and not c.detached,
            "changed rollout",
        )
        require(
            c.tick == t
            and c.stamp_ns == due + 10
            and c.version == max(t - 1, 0)
            and c.source_ns == (due - 2 * PERIOD if t >= 2 else None),
            "age",
        )
        require((state.update() is None) == (t == 0), "missing feedback")


def cycles(trace, labels):
    # Include the three full intervals in the final partial cycle. Throw away no completed switch.
    n, tail = divmod(len(trace), 680)
    hist = Counter()
    partial = 0
    for lo, hi in pairwise(CUTS):
        count = n + int(tail >= hi)
        partial += int(lo < tail < hi)
        for first in range(0, count, 4096):
            idx = 680 * np.arange(first, min(count, first + 4096))[:, None] + np.arange(lo, hi)
            good = (trace[idx] & 1) == labels[lo:hi]
            sums = np.pad(np.cumsum(good, axis=1, dtype=np.int16), ((0, 0), (1, 0)))
            windows = sums[:, 20:] - sums[:, :-20] >= 19
            completed = np.where(windows.any(axis=1), windows.argmax(axis=1) + 20, 0)
            hist.update(map(int, completed))
    return dict(
        total=sum(hist.values()),
        partial=partial,
        missed=hist[0],
        within42=sum(n for t, n in hist.items() if 0 < t <= 42),
        slowest=max(hist, default=0),
        histogram={str(k): v for k, v in hist.items()},
    )


def verify(folder):
    require(sha(ROOT / "research/ENDURANCE_PROTOCOL.md") == PLAN, "protocol")
    models, x, y = fixture()
    model, stream, labels = models[0], x[0], y[0]
    clean = (stream[:, 1] > stream[:, 0]).astype(np.uint64)
    clean[160:300] ^= 1
    clean[420:560] ^= 1
    require(np.array_equal(labels, clean), "switches")
    trace = np.memmap(folder / "steps.bin", mode="r", dtype=np.uint8)
    rows = np.loadtxt(folder / "hours.txt", dtype=np.int64)
    require(rows.shape == (24, 11) and trace.size == 24 * HOUR, "length")
    raw = (folder / "states.bin").read_bytes()
    stride = 8 * int(rows[0, 7])
    require(
        48 <= stride <= 65536 and len(raw) == 24 * stride and np.all(rows[:, 7] * 8 == stride),
        "wire size",
    )
    check_prefix(AuditSession(model, guarded=True), 0, stream, labels, trace)
    by_hour = []
    for k in range(24):
        t = k * HOUR
        window = trace[t : t + HOUR]
        target = labels[np.arange(t, t + HOUR) % 680]
        hits = int(((window & 1) == target).sum())
        modes = np.bincount((window >> 2) & 3, minlength=4)
        safe = (window >> 1) & 1
        require(
            not modes[3] and window.max() < 128 and np.array_equal(safe, np.arange(t, t + HOUR) < 2),
            "invalid flag",
        )
        stage = [int(v) for v in modes[:3]]
        expected = [k + 1, t + HOUR, hits, int(safe.sum()), *stage, stride // 8, 0, 0, 0]
        require(rows[k].tolist() == expected, "hourly counters")
        state = resume(model, raw[k * stride : (k + 1) * stride])
        check_prefix(state, t + HOUR, stream, labels, trace)
        by_hour.append(dict(hour=k + 1, correct=hits, modes=stage, local=int(safe.sum())))
    recovery = cycles(trace, labels)
    require(recovery["total"] == 508235 and not recovery["partial"], "partial cycles")
    report = dict(
        protocol=PLAN,
        physical=False,
        logical_steps=int(trace.size),
        feedback=int(trace.size) - 1,
        correct=sum(h["correct"] for h in by_hour),
        local=2,
        restores=24,
        checked_prefix_steps=24 * 680,
        wire_bytes=stride,
        allocations=0,
        releases=0,
        mutex_locks=0,
        hours=by_hour,
        recovery=recovery,
        traces={name: sha(folder / name) for name in ("steps.bin", "states.bin", "hours.txt")},
    )
    save(folder / "endurance.json", report)
    print("Logical time only", report["correct"], recovery)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    verify(cli.parse_args().folder)
