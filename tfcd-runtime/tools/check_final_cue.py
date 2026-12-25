"""Verify the published readouts by driving the actual step-by-step research controls."""

import argparse
import gzip
import hashlib
import json
import struct
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_confirmed import step_on_point
from check_single_fault import base_mask, get_path
from check_validity import ROOT, require, sha
from confirmed_eval import Confirmed
from feedback_eval import Budget, mask_a

from tfcd.artifacts import fixture
from tfcd.session import AuditSession

PLAN = "a63b08757b2e98820113ae560b244079fa4cd4ceec3729f0af5010d5f4ff3364"
SOURCE = "d688fc6c2a90a048ea3d40ef51ee2cfbeb6aa1d06ffe4d3e60115d5cfbbae9e4"


def observe(state, ctx, hold):
    sealed = state.checkpoint()
    answer = bytes(state.recall(item, ctx) for item in hold)
    require(state.checkpoint() == sealed, "modified by read")
    return answer


def drive(model, lib, x, hold, y, lag, plan, j, world, row):
    action, paid, final = row
    agent = Confirmed(model, lib) if lag else AuditSession(model, library=lib, guarded=True)
    budget = Budget()
    pending = {}
    query = plan.copy()
    given = bytearray()
    previous = None
    before = None
    old = None
    for t, point in enumerate(x):
        if lag:
            chosen = agent.act(point)
        else:
            choice = step_on_point(agent, point, previous)
            chosen = choice.action
        require(action[t] == chosen and paid[t] == query[t], "wrong action or query")
        bit = int(y[t]) ^ int(world == "reversal" and t >= j)
        correct = chosen == bit
        if not lag:
            budget.good += int(correct)
        if query[t]:
            ok = correct != (world == "fault" and t == j)
            pending[t + lag] = (t, ok)
        if t in pending:
            k, outcome = pending.pop(t)
            if k == j:
                old = agent.context if lag else choice.context
                before = observe(agent.projection if lag else agent, old, hold)
            if not outcome:
                count = 2 if lag else 16
                query[t + 1 : t + 1 + count] = True
            if lag:
                agent.accept(x[k], int(action[k]), outcome)
            previous = int(action[k]) ^ int(not outcome)
            given.extend(struct.pack("<HH", k, previous))
        elif not lag:
            r = mask_a(dict(action=chosen, truth=bit, budget=budget))
            previous = chosen ^ int(not r)
            given.extend(struct.pack("<HH", t, previous))
    require(before is not None and old is not None, "no last decision")
    if lag:
        context = agent.context
        state = agent.projection
    else:
        context = step_on_point(agent, x[0], previous).context
        state = agent
    now = observe(state, context, hold)
    require(now == final.astype("u1").tobytes(), "final scores not from replay")
    return given, before, old, context, now, observe(state, old, hold), state.checkpoint()


def replay(job):
    args, clean, bad = job
    j = args[-1]
    base = drive(*args, "fixed", clean)
    error = drive(*args, "fault", bad)
    flip = drive(*args, "reversal", bad)
    require(error == flip, "learner can tell the two worlds apart")
    require(
        base[1:3] == error[1:3] and base[0][:-4] == error[0][:-4] and base[0] != error[0], "earlier state"
    )
    given, prior, old, ctx, after, previous, snapshot = error
    target = args[3][:, 1] > args[3][:, 0]
    reads = [prior, base[4], after, previous]
    bits = np.array([list(item) for item in reads])
    fixed = (bits == target).sum(axis=1).tolist()
    changed = (bits[2:] == ~target).sum(axis=1).tolist()
    require(
        all(u + v == 680 and min(u, v) <= 340 for u, v in zip(fixed[2:], changed, strict=True)),
        "opposite labels",
    )
    h = hashlib.sha256(given + snapshot + b"".join(reads))
    return dict(
        step=j,
        correct=bool(bad[0, j] == args[4][j]),
        contexts=[old, base[3], ctx],
        same=fixed,
        changed=changed,
        different=int((bits[2] != bits[3]).sum()),
        trace=h.hexdigest(),
    )


def verify(ledger, result, workers):
    require(sha(ROOT / "research/FINAL_CUE_PROTOCOL.md") == PLAN, "protocol")
    models, raw, _ = fixture()
    truth = raw[:, :, 1] > raw[:, :, 0]
    truth[:, 160:300] ^= True
    truth[:, 420:560] ^= True
    submitted = json.loads(result.read_bytes())
    h = hashlib.sha256()
    groups = {}
    with (
        TemporaryDirectory() as tmp,
        gzip.open(ledger, "rb") as f,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        libs = {name: compile_variant(Path(tmp), name) for name in ("native", "dual64")}
        for key in ("instant/native", "delayed/native", "delayed/dual64"):
            late = key.startswith("delayed")
            variant = key.split("/")[1]
            jobs = {}
            for rep in range(4 if late else 21):
                for i, model in enumerate(models):
                    clean = get_path(f, h)
                    sites = np.flatnonzero(clean[1])
                    j = int(max(s for s in sites if s <= (675 if late else 679)))
                    bad = None
                    for pos in sites:
                        row = get_path(f, h)
                        if pos == j:
                            bad = row
                    if late or j == 679:
                        args = (
                            model,
                            libs[variant],
                            raw[i],
                            raw[(i + 10) % 20],
                            truth[i],
                            4 if late else 0,
                            base_mask(rep, i, late),
                            j,
                        )
                        jobs[f"{rep}/{200 + i}"] = pool.submit(replay, (args, clean, bad))
            counts = Counter()
            rows = {}
            for who, job in jobs.items():
                r = job.result()
                require(r == submitted["groups"][key]["rows"][who], f"changed {key} {who}")
                rows[who] = r
                a, b, c, d = r["same"]
                counts.update(
                    tests=1,
                    switched=int(r["contexts"][0] != r["contexts"][-1]),
                    prior=a,
                    clean=b,
                    after=c,
                    earlier=d,
                    opposite=680 - c,
                    opposite_earlier=680 - d,
                    different=r["different"],
                    lost=int(c < b),
                    retrieved=int(c < b and d == 680),
                )
            groups[key] = dict(totals=dict(counts), rows=rows)
            print("All three worlds verified", key, len(jobs), flush=True)
        require(not f.read(1) and h.hexdigest() == SOURCE, "ledger")
    require(submitted == dict(protocol=PLAN, ledger=SOURCE, groups=groups), "summary")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ledger", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    verify(args.ledger, args.report, args.workers)
