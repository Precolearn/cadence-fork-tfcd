"""Audit the counterexample from uninstrumented checkpoints and an independent batched inference."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_bank_count import HOT
from check_context_lock import ROOT, check
from check_issued_outcome import action, check_ledger, table
from check_shifted_delay import LAYOUT, recover
from check_switch_confirm import BATCH, CHOICE, RANGE
from check_switch_immediate import new_actor, verify_orders
from check_switch_range import holes, lookup, order_scores, tape_blocks
from check_switch_sealed import RECORD, compile_sealed, nested

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession

SAVED = ROOT / "research/evidence/switch-confirm.json"


def squash(x):
    def calc(arg):
        half = arg * 0.5
        s = half * half
        p = 34459425.0 + s * (4729725.0 + s * (135135.0 + s * (990.0 + s)))
        q = 34459425.0 + s * (16216200.0 + s * (945945.0 + s * (13860.0 + s * 45.0)))
        return half * p / q

    z = calc(x)
    outside = abs(x) > 2.5
    if outside.any():
        tail = np.minimum(abs(x[outside]), 40.0)
        k = np.searchsorted([5.0, 10.0, 20.0, 40.0], tail) + 1
        vals = calc(tail / (1 << k))
        for i in range(4):
            vals = np.where(k > i, 2.0 * vals / (1.0 + vals * vals), vals)
        z[outside] = np.copysign(vals, x[outside])
    return np.where(x < 0, z * 0.1, z)


def normalize(v):
    squares = (v * v).cumsum(1)[:, -1]
    return v * (1 / np.sqrt(squares))[:, None]


def encode(model, words, x):
    # Separate, vectorized implementation with left-to-right binary64 sums.
    layer = words[13:269].view("<f8").reshape(4, 64)
    send = model[256:384].reshape(2, 64)
    back = model[384:512].reshape(2, 64)
    signal = (squash(x)[:, :, None] * layer[None, :, :]).cumsum(1)[:, -1] + model[514:578]
    motor = np.zeros((len(x), 2))
    code = np.zeros_like(motor)
    active = np.ones(len(x), bool)
    hidden = np.zeros_like(signal)
    for _ in range(80):
        a, b = code.T
        h = squash(signal + (a[:, None] * back[0] + b[:, None] * back[1]))
        hidden[active] = h[active]
        values = np.stack([(h * row).cumsum(1)[:, -1] for row in send], axis=1) + model[512:514]
        delta = values - motor
        motor[active] = values[active]
        code[active] = squash(values[active])
        active &= (delta * delta).sum(1) > 1e-20
        if not active.any():
            break
    check(not active.any(), "motor convergence")
    latent = np.zeros((len(x), 12))
    for j, col in enumerate(model[578:].reshape(64, 12)):
        latent += hidden[:, j, None] * col
    return np.c_[normalize(x), normalize(latent)], 0.12 * code


def local(words, context, x, origin):
    a = HOT + context * 482
    size = int(words[a])
    check(3 <= size <= 96 and size == len(origin), "slots")
    cells = words[a + 2 : a + 2 + size * 5].reshape(size, 5)
    keys = cells[:, :4].view("<f8")
    types = cells[:, 4].astype(int) - 2
    weights = (keys[None, :, :] * x[:, None, :4]).cumsum(2)[:, :, -1]
    order = np.argsort(-weights, kind="stable", axis=1)[:, :3]
    answer = np.zeros((len(x), 2))
    v = []
    tick = np.arange(len(x))
    for col in order.T:
        w = types[col]
        amount = np.maximum(weights[tick, col] - 0.7, 0.0) / 0.3 * np.sign(w)
        answer[tick, abs(w) - 1] += amount
        j = int(col[621])
        value = float(weights[621, j])
        if value > 0.7:
            v.append(
                [j, origin[j], int(w[621]), value, float(amount[621]), int((weights[621] == value).sum())]
            )
    return v, answer


def explain(frames, m, held, truth):
    features = [encode(m, row, held) for row, _ in frames]
    result = {}
    for a, b, c in itertools.product((0, 1), repeat=3):
        w, sources = frames[a]
        other = frames[b][0]
        key, bias = features[c]
        neighbors, vote = local(w, int(w[7]), key, sources)
        start = 269 + 32 * int(other[7])
        head = other[start : start + 32].view("<f8").reshape(2, 16)
        dot = (key[:, None, :] * head).cumsum(2)[:, :, -1]
        add = 4.0 * np.maximum(dot * math.sqrt(0.5) - 0.7, 0.0)
        totals = vote + add + bias
        out = (totals[:, 1] > totals[:, 0]).astype("u1")
        result[f"{a}{b}{c}"] = dict(
            neighbors=neighbors,
            missed=np.flatnonzero(out != truth).tolist(),
            parts=np.c_[vote, add, bias, totals][621].tolist(),
            margin=float(totals[621, 1] - totals[621, 0]),
            trace=hashlib.sha256(out.tobytes()).hexdigest(),
        )
    return result


def verify_writes(path, model, x, hold, states):
    issued, _, held, accepted, _, _, paid = states
    contexts = []
    base = AuditSession(model, library=path, guarded=True)
    rows = np.flatnonzero(accepted).tolist()
    earnings = None
    writes = [[], []]
    image = None

    def clone(n):
        if n > 1:
            return AuditSession.restore(model, image, library=path)
        fork = AuditSession(model, library=path, guarded=True)
        if n:
            action(fork, x[rows[0]], None)
        return fork

    n = 0
    for t in range(681):
        if t < 680:
            obs = action(clone(n), x[t], earnings)
            contexts.append(obs.context)
            check(obs.action == issued[t], "actual prediction")
            if t < 4 or not accepted[t - 4]:
                continue
            check(t - 4 == rows[n], "settlement")
            step = action(base, x[t - 4], earnings)
            check(step.action == issued[t - 4], "matched")
            earnings = bool(paid[t - 4])
        else:
            action(base, hold[0], earnings)
        n += 1
        if n < 2:
            continue
        image = base.checkpoint()
        w = np.frombuffer(image, "<u8", offset=64)
        for c in (0, 1):
            ptr = HOT + c * 482
            used = int(w[ptr])
            check(used < 96, "no eviction in this case")
            if used != len(writes[c]):
                j = rows[n - 2]
                check(used == len(writes[c]) + 1 and w[ptr + 1] == used, "write count")
                code = int(w[ptr + 1 + 5 * used]) - 2
                check(code == (1 + int(issued[j])) * (1 if paid[j] else -1), "signed reward")
                obs = w[ptr + 2 + 5 * (used - 1) : ptr + 6 + 5 * (used - 1)].view("<f8")
                check(np.array_equal(obs, normalize(x[[j]])[0]), "write origin")
                writes[c].append([j, t, used - 1, code])
    check(n == len(rows) + 1, "flush")
    predicted = np.array([[base.recall(q, c) for q in hold] for c in (0, 1)])
    selected = int(w[7])
    check(np.array_equal(predicted[selected], held), "final answer")
    record = dict(
        chosen=selected,
        tick=n,
        history=writes,
        contexts=contexts,
        hits=(predicted == (hold[:, 1] > hold[:, 0])).sum(1).tolist(),
        answer=predicted[:, 621].tolist(),
        weights=hashlib.sha256(w[13:269].tobytes()).hexdigest(),
        readout=hashlib.sha256(w[269:525].tobytes()).hexdigest(),
        state=hashlib.sha256(image).hexdigest(),
    )
    return (w, [r[0] for r in writes[selected]]), record


def verify_delayed(folder, proof):
    models, x, _ = fixture()
    m = models[17]
    base = x[17, :, 1] > x[17, :, 0]
    truth = base.copy()
    truth[160:296] ^= True
    truth[416:560] ^= True
    hold = x[7]
    old = hold[:, 1] > hold[:, 0]
    (raw,) = tape_blocks(folder, "late", RECORD.size)
    codes, a, b, pieces = zip(*RECORD.iter_unpack(raw), strict=True)
    check(set(a) == {0.2} and set(b) == {math.nextafter(1.0, 2.0)}, "all thresholds")
    state = table(b"".join(pieces))
    addresses = check_ledger(state, truth, 1, 17, "matched")[0]
    check(np.array_equal(addresses, np.array(codes) - 1), "addresses")
    first, weak = recover(state[:, 0], base, LAYOUT[:1])
    check((first.min() >= 20 and first.max() <= 42) and not weak.any(), "windows")
    hits = (state[:, 2] == old).sum(1)
    fault = codes.index(9)
    check(
        hits[0] == 680 and np.flatnonzero(hits < 680).tolist() == [fault] and hits[fault] == 679,
        "retention",
    )
    bad = [0.2, b[0], 8, *first[0, :, fault].tolist(), 0, 0, 0, 0, -1]
    check(
        proof["late"] == dict(count=len(codes), normal=[[0.2, b[0], 680]], failures=[bad], remaining=[]),
        "example",
    )
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        exe = compile_sealed(root)
        check(nested(exe, 37, raw, truth) == len(codes), "full nested check")
        lib = new_actor(root / "fixed", CHOICE)
        frames, records = zip(
            *(verify_writes(lib, m, x[17], hold, state[j]) for j in [0, fault]), strict=True
        )
        changes = {
            k: np.flatnonzero(state[0, col] ^ state[fault, col]).tolist()
            for col, k in enumerate(["issued", "asked", "held", "kept", "replay", "reported", "paid"])
        }
        changes["context"] = [
            j
            for j, pair in enumerate(zip(*(r["contexts"] for r in records), strict=True))
            if pair[0] != pair[1]
        ]
        trace = proof["mechanism"]
        check(trace["states"] == list(records) and trace["changes"] == changes, "history")
        trial = explain(frames, m, hold, old)
        check(trial == trace["cube"], "reconstructed vote totals")
        check(
            trace
            == dict(
                schema="tfcd.outage-trace.v1",
                protocol=proof["protocol"],
                parent=digest(SAVED),
                target=int(old[621]),
                states=list(records),
                changes=changes,
                cube=trial,
            ),
            "mechanism",
        )


def verify(har, folder, report, workers):
    proof = json.loads(report.read_bytes())
    source = json.loads(SAVED.read_bytes())
    protocol = digest(ROOT / "research/SWITCH_OUTAGE_PROTOCOL.md")
    tape = json.loads((folder / "segments.json").read_bytes())
    check(
        tape
        == dict(
            schema="tfcd.switch-outage-tape.v1",
            protocol=protocol,
            parent=digest(SAVED),
            previous=digest(RANGE),
            har=digest(har),
            now=tape["now"],
            late=tape["late"],
        ),
        "history",
    )
    verify_delayed(folder, proof)
    scores = order_scores(folder, har, source["cells"], BATCH)
    failures = []
    orders = {}
    for name, world in scores.items():
        orders[name] = {}
        for k, parts in world.items():
            gains = np.asarray(parts)[:, 2].astype(int)
            orders[name][k] = [len(parts), int(gains.min()), int(gains.max()), lookup(parts, CHOICE)[2]]
            failures.extend([a, b] for a, b, n, _ in parts if n < 0)
    fresh = holes(failures)
    before = json.loads(RANGE.read_bytes())["allowed"]["joint48"]
    both = []
    for a, b in fresh:
        for c, d in before:
            if min(b, d) >= max(a, c):
                both.append([max(a, c), min(b, d)])
    check(
        proof
        == dict(
            schema="tfcd.switch-outage.v1",
            protocol=protocol,
            tape=tape,
            late=proof["late"],
            margins=dict(fresh=fresh, both=both, by_order=orders),
            admitted=[],
            mechanism=proof["mechanism"],
        ),
        "outage",
    )
    verify_orders(har, folder, workers, source, BATCH, [(CHOICE, 3)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    verify(opt.har, opt.folder, opt.report, opt.workers)
    print(
        "Verified all shifted segments, local writes, votes, eight crossovers, paired scores and intervals."
    )
