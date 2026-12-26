"""Measure why the original policy stored each accepted signed vote, before insertion."""

import ctypes as ct
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_issued_outcome import action
from context_lock_build import build, replace_one
from fault_eval import demand
from switch_outage_eval import BAD, PERSON, shifted
from write_reasons_eval import BASE, variant

from tfcd.session import AuditSession, native

# Diagnostic copy only. The host calls this synchronously from a single thread.
PROBE = """
use core::sync::atomic::{AtomicU64, Ordering};
static LAST_ENTRY: [AtomicU64; 11] = [const {AtomicU64::new(0)}; 11];
#[no_mangle]
pub extern "C" fn entry_column(index: usize) -> u64 {
    LAST_ENTRY[index].load(Ordering::Relaxed)
}
"""
BEFORE = """
        let old = self.context;
        let old_vote = self.votes(old, &self.last_key, enabled)[a];
"""
AFTER = """
        let new_vote = self.votes(self.context, &self.last_key, enabled)[a];
        let columns = [self.expected, a as u64, u64::from(reward), signed.to_bits(),
            self.ans.mode as u64, old as u64, old_vote.to_bits(), self.context as u64,
            new_vote.to_bits(), if insert {self.hot[self.context].next as u64} else {96},
            u64::from(enabled)];
        for (i,v) in columns.iter().enumerate() {
            LAST_ENTRY[i].store(*v,Ordering::Relaxed);
        }
"""
FIELDS = [
    "source",
    "consumed",
    "action",
    "reward",
    "signed",
    "mode",
    "before",
    "prior_score",
    "selected",
    "score",
    "mask",
    "slot",
    "enabled",
]


def instrument(root):
    actor, ctrl, _ = variant("m7")
    first = "let signed = if reward"
    actor = replace_one(actor, first, BEFORE + first)
    actor = replace_one(actor, "if insert\n", AFTER + "if insert\n")
    return build(root / "trace", actor + PROBE, ctrl)


def explain(lib, data, fault):
    models, x, _ = shifted()
    sent, asked, _, used, again, _, paid = data
    session = AuditSession(models[PERSON], library=lib, guarded=True)
    get = native(lib).entry_column
    get.argtypes = [ct.c_size_t]
    get.restype = ct.c_uint64
    rows = np.flatnonzero(used).tolist()
    entries = []
    ticks = [v + 4 for v in rows] + [680]
    reward = None
    for k, point in enumerate([*x[PERSON, rows], x[(PERSON + 10) % 20, 0]]):
        choice = action(session, point, reward)
        if k:
            j = rows[k - 1]
            columns = np.array([get(i) for i in range(11)], dtype="<u8")
            v = columns.view("<f8")
            tick, a, r, _, mode, prior, _, ctx, _, slot, fresh = columns.tolist()
            demand(
                tick == k and sent[j] == again[j] == a and paid[j] == r and ctx == choice.context,
                "write probe alignment",
            )
            bits = int(v[3] > 0.2) + 2 * int(mode == 1) + 4 * int(v[8] < 0.2)
            demand(bool(bits) == (slot < 96), "entry rule")
            entries.append(
                [
                    j,
                    ticks[k],
                    a,
                    r,
                    float(v[3]),
                    mode,
                    prior,
                    float(v[6]),
                    ctx,
                    float(v[8]),
                    bits,
                    slot,
                    fresh,
                ]
            )
        if k < len(rows):
            demand(choice.action == sent[rows[k]], "settled")
            reward = bool(paid[rows[k]])
    missing = [t for t in np.flatnonzero(asked).tolist() if t == fault or t >= 676]
    rejected = [t for t in np.flatnonzero(asked & ~used).tolist() if t not in missing]
    demand(
        all(again[t] != sent[t] for t in rejected)
        and len(entries) + len(rejected) + len(missing) == int(asked.sum()),
        "ledger",
    )
    return dict(fault=fault, entries=entries, missing=missing, rejected=rejected)


def trace_pair(tables):
    parent = json.loads(BASE.read_bytes())["mechanism"]["states"]
    with TemporaryDirectory() as folder:
        lib = instrument(Path(folder))
        runs = [explain(lib, array, f) for array, f in zip(tables, (-1, BAD), strict=True)]
    for row, old in zip(runs, parent, strict=True):
        actual = [[], []]
        for j, t, a, r, _, _, _, _, ctx, _, _, slot, _ in row["entries"]:
            if slot != 96:
                actual[ctx].append([j, t, slot, (1 + a) * (1 if r else -1)])
        demand(actual == old["history"], "original insertions")
    return dict(fields=FIELDS, runs=runs)
