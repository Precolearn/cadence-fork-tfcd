"""Observe one-nanosecond expiry interventions on two unchanged native interfaces."""

import argparse
import gzip
import hashlib
import json
import struct
from pathlib import Path

import hard_eval as hard
from capacity_build import compile_variant
from capacity_eval import pack
from context_lock_build import ROOT
from fault_eval import demand

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession

DESIGN = "41c4e4252f7a14a69ce71ee1069120ae6fe5e82ea0d605ea082f348138147739"
CAPACITY = ROOT / "research/evidence/capacity.json"
MODES = ("timely", "late", "disagree", "lead", "lead_diff")
LAST = 638
SPAN = 43


def step(session, x, y, t, delay):
    start = 1 + 3999995 * t
    reward = None if t == 0 else bool(session.last_action == y[t - 1])
    c = session.observe(x[t], reward, release_ns=start, entered_ns=start, stamp_ns=start + delay)
    update = session.update()
    a, h = struct.unpack_from("<2Q", c.raw, 72)
    demand(
        c.tick == t and not c.detached and session.pending == 0 and (update is None) == (t == 0),
        "timeline",
    )
    demand(c.local == (t < 2 or delay > 10) and c.action == (h if c.local else a), "deadline")
    if t >= 2:
        demand(c.source_ns == start - 7999990, "wrong version")
    return c.raw + (update or b""), c.context, a, h, c.action, c.local


def branch_ok(plain, other):
    # Up to and including both candidates, plus the motor bound and pending update.
    return plain[:88] == other[:88] and plain[120:] == other[120:]


def early_ok(plain, early):
    return plain[:104] == early[:104] and plain[112:] == early[112:]


def keep_local(mode, net, different):
    if mode == "timely":
        return False
    if mode == "late":
        return True
    if mode == "disagree":
        return different
    if mode == "lead":
        return net > 0
    if mode == "lead_diff":
        return net > 0 and different
    raise ValueError(mode)


def trace(lib, model, x, y, mode):
    session = AuditSession(model, library=lib, guarded=True)
    history = []
    states = []
    steps = []
    for t in range(len(y)):
        preview = t >= 60 and (mode == "disagree" or (mode == "lead_diff" and sum(history[-8:]) > 0))
        saved = session.checkpoint() if preview or (mode == "timely" and 60 <= t < LAST) else None
        states.append(saved)
        # Only the proposals and the previous eight settled comparisons can influence this tick.
        late = t >= 60 and keep_local(mode, sum(history[-8:]), True)
        if preview:
            trial = step(session, x, y, t, 10)
            late = keep_local(mode, sum(history[-8:]), trial[2] != trial[3])
            if late:
                session = AuditSession.restore(model, saved, library=lib)
                result = step(session, x, y, t, 11)
                demand(branch_ok(trial[0], result[0]), "preview affected input")
            else:
                result = trial
        else:
            result = step(session, x, y, t, 10 + late)
        history.append(int(result[3] == int(y[t])) - int(result[2] == int(y[t])))
        steps.append(result)
        if mode == "timely" and t >= 102:
            states[t - 42] = (states[t - 42], hashlib.sha256(session.checkpoint()).digest())
    bits = ["".join(str(int(v[k])) for v in steps) for k in range(1, 6)]
    return bits, steps, states


def forks(model, lib, x, y, steps, states):
    masks = []
    ledger = hashlib.sha256()
    for t in range(60, LAST):
        state, expected = states[t]
        early = AuditSession.restore(model, state, library=lib)
        late = AuditSession.restore(model, state, library=lib)
        action = context = 0
        for offset in range(SPAN):
            i = t + offset
            base = steps[i]
            placebo = step(early, x, y, i, 9 if not offset else 10)
            expired = step(late, x, y, i, 11 if not offset else 10)
            if offset == 0:
                demand(
                    branch_ok(base[0], expired[0]) and early_ok(base[0], placebo[0]), "moved outside seal"
                )
            else:
                demand(placebo[0] == base[0], "earlier decision changed subsequent replay")
            ledger.update(expired[0])
            action |= expired[4] << offset
            context |= int(base[1] != expired[1]) << offset
        demand(hashlib.sha256(early.checkpoint()).digest() == expected, "placebo checkpoint")
        ledger.update(late.checkpoint())
        masks.append([action, context])
    return masks, ledger.hexdigest()


def execute(model, lib, x, y, row, layout):
    base, steps, states = trace(lib, model, x, y, "timely")
    path = row["paths"][layout]
    demand("".join(map(str, map(int, y))) == row["truth"], "changed labels")
    demand(
        base[0] == path["context"] and base[2:] == [path["local"], path["action"], path["safe"]],
        "changed capacity path",
    )
    routes = {"timely": base}
    for key in MODES[1:]:
        routes[key] = trace(lib, model, x, y, key)[0]
    pairs, stamp = forks(model, lib, x, y, steps, states)
    return dict(routes=routes, pairs=pairs, stamp=stamp)


def generate(har, capacity, out):
    demand(digest(ROOT / "research/EXPIRY_PROTOCOL.md") == DESIGN, "plan")
    reference = json.loads(CAPACITY.read_bytes())
    demand(digest(har) == reference["har"] and digest(capacity) == reference["ledger"], "inputs")
    models, raw, truth = fixture()
    tr, a, _, te, b, _ = hard.load_har(har)
    banks = dict(real=hard.real_bank(tr, a, te, b))
    out.mkdir(parents=True, exist_ok=False)
    libs = {layout: compile_variant(out, layout) for layout in ("native", "dual64")}
    for layout in libs:
        for part in ("control", "actor"):
            demand(
                digest(out / layout / "src" / (part + ".rs")) == reference["source"][layout][part],
                "module",
            )
    with (
        (out / "expiry.jsonl.gz").open("xb") as f,
        gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as dest,
    ):
        count = 0
        with capacity.open() as records:
            for line in records:
                row = json.loads(line)
                if row["track"] == "margin":
                    continue
                i = row["index"]
                x, y, *_ = pack(row["track"], row["world"], i, banks, raw, truth)
                for layout, lib in libs.items():
                    run = execute(models[i], lib, x, y, row, layout)
                    run["source"] = [layout, row["track"], row["world"], i]
                    dest.write((json.dumps(run, sort_keys=True, separators=(",", ":")) + "\n").encode())
                    count += 1
                if i % 5 == 0 or i == 19:
                    print(row["track"], row["world"], i, count, flush=True)
        demand(count == 200, "grid")
    print("Verified", count * (LAST - 60), "pairs", digest(out / "expiry.jsonl.gz"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "capacity", "folder"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    generate(args.har, args.capacity, args.folder)
