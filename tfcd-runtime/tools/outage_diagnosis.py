"""Trace the locked probe after a missing receipt. The held questions never enter training."""

import argparse
import ctypes as ct
import gzip
import hashlib
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_bank_count import HOT
from check_impulse_limit import unpack
from check_issued_outcome import action, check_ledger
from context_lock_build import build
from fault_eval import demand, save
from switch_confirm_eval import LABEL, locked
from switch_outage_eval import BAD, CONFIRM, CUTS, DESIGN, ITEM, PARENT, PERSON, PHASE, PLAN, shifted

from tfcd.artifacts import digest
from tfcd.session import AuditSession, native

# The copied actor exports a read-only diagnostic. The final states and
# condition codes are arguments, never reconstructed using held labels.
PROBE = """
#[no_mangle]
unsafe extern "C" fn probe_frozen(ring:*const Actor, head:*const Actor, weights:*const Actor,
    model:*const Model, local:usize, which:usize, x:*const [f64;4], out:*mut [f64;24]) -> i32 {
    let (a,b,c,m,p,v)=unsafe {(&*ring,&*head,&*weights,&*model,&*x,&mut *out)};
    if local >= a.count || which >= b.count || c.staged || c.detached {return -1;}
    let mut state=Point::ZERO;
    let mut key=[0.;16];
    if !m.infer(p,&c.snapshot.weights,&m.basis,&mut key,&mut state) {return -2;}
    v[..16].copy_from_slice(&key);
    let votes=a.hot[local].votes(&key[..4]);
    for arm in 0..2 {
        let mut dot=0.;
        for (x,w) in key.iter().zip(b.snapshot.readout[which][arm]) {dot+=x*w;}
        v[16+arm]=votes[arm];
        v[18+arm]=4.*(dot*core::f64::consts::FRAC_1_SQRT_2-0.7).max(0.);
        v[20+arm]=0.12*state.fired[arm];
        v[22+arm]=v[16+arm]+v[18+arm]+v[20+arm];
    }
    i32::from(v[23]>v[22])
}
"""


def example(folder):
    source = json.loads(CONFIRM.read_bytes())
    demand(
        digest(DESIGN) == PLAN
        and digest(CONFIRM) == PARENT
        and digest(folder / "confirmation.gz") == source["archive"],
        "evidence",
    )
    with gzip.open(folder / "confirmation.gz", "rb") as tape:
        for row in source["runs"]:
            raw = tape.read(850 * row["paths"])
            demand(hashlib.sha256(raw).hexdigest() == row["trace"], "history")
        demand(
            not tape.read(1)
            and row["person"] == PERSON
            and row["phase"] == PHASE
            and row["failed"] == [BAD]
            and row["cuts"] == list(CUTS),
            "subject",
        )
    table, _ = unpack(raw)
    sites = check_ledger(table, shifted()[2][PERSON], PHASE, PERSON, "matched")[0]
    return table[0], table[sites.tolist().index(BAD)]


def wire(session):
    return np.frombuffer(session.checkpoint(), "<u8", offset=64)


def ring(words, c):
    off = HOT + 482 * c
    n, tail = map(int, words[off : off + 2])
    data = words[off + 2 : off + 2 + 5 * n].reshape(n, 5)
    return tail, data[:, :4].view("<f8"), data[:, 4].astype(int) - 2


def record_write(words, history, slots, previous, table, issued_at):
    for c in range(2):
        end, keys, values = ring(words, c)
        slot = len(history[c]) % 96
        if end != slot:
            demand(end == (slot + 1) % 96 and c == words[7] and previous is not None, "single insertion")
            label = (1 + int(table[0, previous])) * (1 if table[6, previous] else -1)
            demand(values[slot] == label, "receipt label")
            history[c].append([previous, issued_at, slot, label])
            slots[c][slot] = previous
        demand(len(keys) == min(96, len(history[c])), "size")


def settle(lib, model, x, hold, table, fault):
    sent, asked, held, used, replay, _, paid = table
    live = AuditSession(model, guarded=True, library=lib)
    image = None
    first = None
    previous = None
    reward = None
    history = [[], []]
    slots = [{}, {}]
    contexts = []

    def fork(point):
        if image is None:
            trial = AuditSession(model, guarded=True, library=lib)
            if first is not None:
                action(trial, x[first], None)
        else:
            trial = AuditSession.restore(model, image, library=lib)
        return trial, action(trial, point, reward)

    for t, point in enumerate(x):
        _, issued = fork(point)
        demand(issued.action == sent[t], "issued")
        contexts.append(issued.context)
        j = t - 4
        if j < 0 or not asked[j] or j == fault:
            continue
        _, again = fork(x[j])
        demand(again.action == replay[j] and used[j] == (again.action == sent[j]), "replay")
        if used[j]:
            now = action(live, x[j], reward)
            demand(now.action == sent[j], "written")
            if first is None:
                first = j
            else:
                image = live.checkpoint()
                record_write(wire(live), history, slots, previous, table, t)
            reward = bool(paid[j])
            previous = j
    frozen, last = fork(hold[0])
    words = wire(frozen)
    record_write(words, history, slots, previous, table, 680)
    demand(last.context == words[7] and words[6] == 2, "contexts")
    snap = frozen.checkpoint()
    recalled = []
    for c in range(2):
        recalled.append(np.asarray([frozen.recall(z, c) for z in hold], dtype="u1"))
    demand(np.array_equal(recalled[last.context], held) and snap == frozen.checkpoint(), "frozen answers")
    return frozen, contexts, history, slots, recalled


def votes(words, context, point, sources):
    _, keys, labels = ring(words, context)
    similarity = sum(keys[:, j] * point[j] for j in range(4))
    selected = np.argsort(-similarity, kind="stable")[:3]
    info = []
    margins = [0.0, 0.0]
    for slot in selected:
        value = float(similarity[slot])
        if value <= 0.7:
            continue
        code = int(labels[slot])
        weight = (value - 0.7) / 0.3 * (1 if code > 0 else -1)
        margins[abs(code) - 1] += weight
        info.append(
            [int(slot), sources[int(slot)], code, value, weight, int((similarity == value).sum())]
        )
    return info, margins


def cube(lib, model, hold, truth, states):
    probe = native(lib).probe_frozen
    probe.argtypes = [ct.c_void_p] * 4 + [ct.c_size_t, ct.c_size_t, ct.c_void_p, ct.c_void_p]
    probe.restype = ct.c_int
    models = [s[0] for s in states]
    words = [wire(s) for s in models]
    selected = [int(w[7]) for w in words]
    report = {}
    for x, y, z in itertools.product(range(2), repeat=3):
        row = np.empty(24, "<f8")
        output = bytearray()
        for q in hold:
            answer = probe(
                models[x]._actor,
                models[y]._actor,
                models[z]._actor,
                model.ctypes.data,
                selected[x],
                selected[y],
                q.ctypes.data,
                row.ctypes.data,
            )
            demand(answer in (0, 1) and np.isfinite(row).all(), "probe")
            output.append(answer)
            if len(output) == ITEM + 1:
                part = row[16:].tolist()
                info, local = votes(words[x], selected[x], row[:4], states[x][3][selected[x]])
                demand(local == part[:2], "votes")
        actual = np.frombuffer(output, "u1")
        if x == y == z:
            demand(np.array_equal(actual, states[x][4][selected[x]]), "endpoint")
        report[f"{x}{y}{z}"] = dict(
            missed=np.flatnonzero(actual != truth).tolist(),
            parts=part,
            margin=part[7] - part[6],
            neighbors=info,
            trace=hashlib.sha256(output).hexdigest(),
        )
    demand(
        all(np.array_equal(w, wire(s)) for w, s in zip(words, models, strict=True)), "probe changed state"
    )
    return report


def diagnose(folder):
    models, x, _ = shifted()
    model = models[PERSON]
    hold = x[(PERSON + 10) % 20]
    truth = hold[:, :2].argmax(1)
    cases = example(folder)
    actor, ctl, _ = locked(LABEL)
    with TemporaryDirectory() as tmp:
        lib = build(Path(tmp) / "outage", actor + PROBE, ctl)
        states = [
            settle(lib, model, x[PERSON], hold, table, fault)
            for table, fault in zip(cases, (-1, BAD), strict=True)
        ]
        observed = cube(lib, model, hold, truth, states)
        summaries = []
        for v, ctx, history, _, pred in states:
            wire_data = wire(v)
            summaries.append(
                dict(
                    chosen=int(wire_data[7]),
                    tick=v.next_tick,
                    history=history,
                    contexts=ctx,
                    hits=[int((row == truth).sum()) for row in pred],
                    answer=[int(row[ITEM]) for row in pred],
                    weights=hashlib.sha256(wire_data[13:269].tobytes()).hexdigest(),
                    readout=hashlib.sha256(wire_data[269:525].tobytes()).hexdigest(),
                    state=hashlib.sha256(v.checkpoint()).hexdigest(),
                )
            )
    changes = {
        k: np.flatnonzero(cases[0][i] != cases[1][i]).tolist()
        for i, k in enumerate(["issued", "asked", "held", "kept", "replay", "reported", "paid"])
    }
    changes["context"] = np.flatnonzero(np.array(states[0][1]) != states[1][1]).tolist()
    return dict(
        schema="tfcd.outage-trace.v1",
        protocol=PLAN,
        parent=PARENT,
        target=int(truth[ITEM]),
        states=summaries,
        cube=observed,
        changes=changes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, diagnose(args.folder))
