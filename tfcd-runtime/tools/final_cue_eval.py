"""Replay a final mistaken check and a real final reversal on the same visible history."""

import argparse
import gzip
import hashlib
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from fault_eval import demand, save
from learning_eval import advance
from single_fault_eval import CASES, ROOT
from single_fault_scores import read_family

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession

PLAN = "a63b08757b2e98820113ae560b244079fa4cd4ceec3729f0af5010d5f4ff3364"
LEDGER = "d688fc6c2a90a048ea3d40ef51ee2cfbeb6aa1d06ffe4d3e60115d5cfbbae9e4"
PROTOCOL = ROOT / "research/FINAL_CUE_PROTOCOL.md"


def terminal(batch, lag):
    sites = np.flatnonzero(batch[0, 1, : 680 - lag])
    if not lag and sites[-1] != 679:
        return None
    j = int(sites[-1])
    bad = batch[len(sites)]
    demand(
        j >= 560 and np.array_equal(np.flatnonzero(bad[1, : 680 - lag]), sites), "changed settled queries"
    )
    demand(np.array_equal(batch[0, :2, : j + lag + 1], bad[:2, : j + lag + 1]), "prefix mismatch")
    return j, bad


def adopted(a, q, truth, j, lag, flip):
    """Return only the targets seen by the learner, including masked unaudited feedback."""
    known = []
    right = lies = 0
    for t in range(680 - lag):
        if lag and not q[t]:
            continue
        bit = int(truth[t])
        right += int(bit == a[t])
        if q[t]:
            bit ^= int(flip and t == j)
        elif a[t] != bit and 7 * (lies + 1) <= 3 * right:
            bit = int(a[t])
            lies += 1
        known.append((t, bit))
    return known


def deliver(state, point, target):
    correct = None if target is None else bool(state.last_action == target)
    return advance(state, point, correct, state.next_tick, 0)


def clone(model, lib, state):
    return AuditSession.restore(model, state.checkpoint(), library=lib)


def read(state, ctx, x):
    saved = state.checkpoint()
    out = np.fromiter((state.recall(v, ctx) for v in x), dtype="u1")
    demand(saved == state.checkpoint(), "recall wrote state")
    return out


def replay(model, lib, x, hold, lag, normal, altered):
    demand(normal[:-1] == altered[:-1] and normal[-1][1] != altered[-1][1], "last outcome only")
    state = AuditSession(model, library=lib, guarded=True)
    target = None
    first = normal[:-1]
    for t, v in first:
        deliver(state, x[t], target)
        target = v
    if lag:
        preview = clone(model, lib, state)
        old = deliver(preview, x[first[-1][0]], target).context
        prior = read(preview, old, hold)
    j = normal[-1][0]
    previous = deliver(state, x[j], target).context
    if lag:
        demand(old == previous, "previous active context")
    else:
        old = previous
        prior = read(state, old, hold)
    probe = x[j] if lag else x[0]
    original = clone(model, lib, state)
    clean = deliver(original, probe, normal[-1][1]).context
    unchanged = read(original, clean, hold)
    end = deliver(state, probe, altered[-1][1]).context
    selected = read(state, end, hold)
    earlier = read(state, old, hold)
    return [old, clean, end], [prior, unchanged, selected, earlier], state.checkpoint()


def inspect(batch, lag, model, lib, x, hold, truth):
    pair = terminal(batch, lag)
    if pair is None:
        return None
    j, bad = pair
    a, q, frozen = bad
    clean = adopted(*batch[0, :2], truth, j, lag, False)
    faulty = adopted(a, q, truth, j, lag, True)
    reversed_truth = truth.copy()
    reversed_truth[j:] ^= 1
    changed = adopted(a, q, reversed_truth, j, lag, False)
    demand(faulty == changed, "distinct learner inputs")
    cues, outputs, sealed = replay(model, lib, x, hold, lag, clean, faulty)
    demand(
        np.array_equal(outputs[1], batch[0, 2]) and np.array_equal(outputs[2], frozen), "frozen result"
    )
    base = np.argmax(hold[:, :2], axis=1)
    scores = [int(np.count_nonzero(y == base)) for y in outputs]
    other = [int(np.count_nonzero(y != base)) for y in outputs[2:]]
    demand(all(a + b == 680 for a, b in zip(scores[2:], other, strict=True)), "opposing targets")
    diff = int(np.count_nonzero(outputs[2] != outputs[3]))
    h = hashlib.sha256(np.asarray(faulty, dtype="<u2").tobytes())
    h.update(sealed)
    for y in outputs:
        h.update(y.tobytes())
    return dict(
        step=j,
        correct=bool(a[j] == truth[j]),
        contexts=cues,
        same=scores,
        changed=other,
        different=diff,
        trace=h.hexdigest(),
    )


def evaluate(ledger, output):
    demand(digest(PROTOCOL) == PLAN, "protocol")
    models, x, y = fixture()
    groups = {}
    h = hashlib.sha256()
    with TemporaryDirectory() as tmp, gzip.open(ledger, "rb") as f:
        libs = {nm: compile_variant(Path(tmp), nm) for nm in ("native", "dual64")}
        for clock, name, reps in CASES:
            rows = {}
            total = Counter()
            for r in range(reps):
                for i in range(20):
                    batch = read_family(f, h)
                    row = inspect(
                        batch,
                        4 if clock == "delayed" else 0,
                        models[i],
                        libs[name],
                        x[i],
                        x[(i + 10) % 20],
                        y[i],
                    )
                    if row is None:
                        continue
                    rows[f"{r}/{200 + i}"] = row
                    prior, clean, after, earlier = row["same"]
                    total.update(
                        tests=1,
                        switched=int(row["contexts"][0] != row["contexts"][2]),
                        prior=prior,
                        clean=clean,
                        after=after,
                        earlier=earlier,
                        opposite=row["changed"][0],
                        opposite_earlier=row["changed"][1],
                        different=row["different"],
                        lost=int(after < clean),
                        retrieved=int(after < clean and earlier == 680),
                    )
            key = f"{clock}/{name}"
            groups[key] = dict(totals=total, rows=rows)
            print(key, total, flush=True)
        demand(not f.read(1) and h.hexdigest() == LEDGER, "source traces")
    demand(digest(PROTOCOL) == PLAN, "changed protocol")
    save(output, dict(protocol=PLAN, ledger=LEDGER, groups=groups))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ledger", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    evaluate(args.ledger, args.output)
