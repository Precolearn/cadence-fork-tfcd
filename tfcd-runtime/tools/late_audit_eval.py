"""Audit delayed binary evidence on copies of the existing native learners. No actuator calls."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from capacity_build import MAIN, compile_variant
from fault_eval import demand, save
from feedback_eval import Budget, mask_a, truth
from learning_eval import SWITCHES, advance, recovery
from quorum_eval import CONDITIONS, draw, majority, pack
from quorum_scores import unpack

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession

PROTOCOL = Path(__file__).resolve().parents[1] / "research/LATE_AUDIT_PROTOCOL.md"
PLAN = "46eb4b269a77c097d92e6d365336f5d2ec13d7aff2cc5b9a232714a381b3bce2"
CASES = dict(none=0, now=0, ignore4=4, single1=1, single4=4, pair1=1, pair4=4, common4=4)


class Tail:
    """Store just the unresolved audited snapshots. Change the derived trajectory only."""

    def __init__(self, model, lib):
        self.model = model
        self.lib = lib
        self.state = AuditSession(model, library=lib, guarded=True)
        self.slots = {}
        self.records = {}
        self.outcome = None
        self.steps = self.disagreements = self.peak = self.bytes = 0

    def issue(self, t, x):
        return advance(self.state, x, self.outcome, t, 0).action

    def observe(self, t, x, action, report, keep):
        self.records[t] = (x, action, action ^ int(not report))
        if keep:
            # Before any settled result, only the founder and the first observation are valid.
            payload = self.state.checkpoint() if t else b""
            self.slots[t] = payload
            self.peak = max(self.peak, len(self.slots))
            self.bytes = max(self.bytes, len(payload))

    def resolve(self, t, start, corrected):
        """A late success bit refers to the issued action, never to a replay choice."""
        if corrected is not None:
            x, issued, label = self.records[start]
            new = issued ^ int(not corrected)
            if new != label:
                self.records[start] = (x, issued, new)
                if start < t:
                    if start:
                        self.state = AuditSession.restore(self.model, self.slots[start], library=self.lib)
                    else:
                        self.state = AuditSession(self.model, library=self.lib, guarded=True)
                        demand(
                            advance(self.state, x, None, 0, 0).action == issued, "first choice changed"
                        )
                    for k in range(start + 1, t + 1):
                        point, original, _ = self.records[k]
                        reward = self.state.last_action == self.records[k - 1][2]
                        choice = advance(self.state, point, reward, k, 0)
                        self.steps += 1
                        self.disagreements += int(choice.action != original)
                        if k in self.slots:
                            self.slots[k] = self.state.checkpoint()
        self.outcome = self.state.last_action == self.records[t][2]
        self.records.pop(start, None)
        self.slots.pop(start, None)

    def freeze(self, x, hold):
        ctx = advance(self.state, x, self.outcome, self.state.next_tick, 0).context
        saved = self.state.checkpoint()
        answer = pack([self.state.recall(q, ctx) for q in hold])
        demand(saved == self.state.checkpoint(), "query wrote to memory")
        return answer


def run(model, x, hold, lib, mode, plan, u, case):
    tail = Tail(model, lib)
    budget = Budget()
    lag = CASES[case]
    pair = case in ("pair1", "pair4", "common4")
    until = -1
    actions, reports, queries, judgments = [], [], [], []
    spent = 0
    for t, point in enumerate(x):
        action = tail.issue(t, point)
        label = truth(point, t, True)
        right = action == label
        budget.good += int(right)
        check = case != "none" and (t in plan or t <= until or (pair and t - 1 in plan))
        report = right
        if mode == "blind" or (mode == "aware" and not check):
            report = mask_a(dict(action=action, truth=label, budget=budget))
        verdict = False
        if check:
            errors = u[t] < 0.01
            if case == "common4":
                errors[:] = errors[0]
            verdict, asked = majority(right, errors)
            spent += asked
        actions.append(action)
        reports.append(report)
        queries.append(check)
        judgments.append(verdict)
        tail.observe(t, point, action, report, check and lag > 0 and case != "ignore4")
        origin = t - lag
        reply = None
        if origin >= 0 and queries[origin]:
            if not judgments[origin]:
                until = t + 16
            if case != "ignore4":
                reply = judgments[origin]
        tail.resolve(t, origin, reply)
        demand(len(tail.records) <= lag and len(tail.slots) <= lag, "unbounded wait")
    return dict(
        actions=pack(actions),
        reports=pack(reports),
        queries=pack(queries),
        judgments=pack(judgments),
        hold=tail.freeze(x[0], hold),
        votes=spent,
        replayed=tail.steps,
        different=tail.disagreements,
        peak=tail.peak,
        checkpoint=tail.bytes,
    )


def block(args):
    root, rep, i = args
    models, raw, _ = fixture()
    plan, u = draw(25122511, rep, i)
    rows = []
    for version in ("native", MAIN):
        lib = root / version / "target/release/libtfcd_s1.so"
        for case in CASES:
            for mode in ("honest",) if case == "none" else CONDITIONS:
                result = run(models[i], raw[i], raw[(i + 10) % 20], lib, mode, plan, u, case)
                rows.append(dict(variant=version, rep=rep, i=i, case=case, mode=mode, **result))
    return rows


def tally(cell, row, right, hold):
    checks = unpack(row, "queries")
    report = unpack(row, "reports")
    verdict = unpack(row, "judgments")
    lag = CASES[row["case"]]
    arrived = checks & (np.arange(680) < 680 - lag)
    changed = arrived & (report != verdict) & (row["case"] != "ignore4")
    d = cell["schedules"][row["rep"]]
    d.update(
        queries=int(checks.sum()),
        votes=row["votes"],
        arrived=int(arrived.sum()),
        corrected=int((changed & (verdict == right)).sum()),
        introduced=int((changed & (verdict != right)).sum()),
        replayed=row["replayed"],
        different=row["different"],
        correct=int(right[60:].sum()),
        lies=int((report != right).sum()),
        hold=int((unpack(row, "hold") == hold).sum()),
    )
    cell["peak"] = max(cell["peak"], row["peak"])
    cell["bytes"] = max(cell["bytes"], row["checkpoint"])
    for j, (a, b) in enumerate(zip(SWITCHES, (*SWITCHES[1:], 680), strict=True)):
        steps = recovery(right[a:b].tolist())
        ok = steps is not None and steps <= 42
        cell["per_switch"][j] += int(ok)
        cell["slowest"] = max(cell["slowest"], steps or 0)
        d.update(recovered=int(ok), missed=int(steps is None))


def summarize(path):
    _, raw, y = fixture()
    original = np.argmax(raw[:, :, :2], axis=2)
    # The fixture's original labels include the four reversals.
    cells = {}
    count = 0
    with path.open() as f:
        for row in map(json.loads, f):
            count += 1
            i = row["i"]
            key = "/".join(row[k] for k in ("variant", "mode", "case"))
            if key not in cells:
                cells[key] = dict(
                    schedules=[Counter() for _ in range(21)],
                    per_switch=[0] * 4,
                    slowest=0,
                    peak=0,
                    bytes=0,
                )
            tally(cells[key], row, unpack(row, "actions") == y[i], original[(i + 10) % 20])
    demand(count == 18480, "short ledger")
    for key, c in cells.items():
        base = cells[key.split("/")[0] + "/honest/none"]["schedules"]
        ds = c["schedules"]
        c["worst_drop"] = max(b["hold"] - v["hold"] for b, v in zip(base, ds, strict=True))
        c["pass"] = all(d["recovered"] == 80 for d in ds) and c["worst_drop"] <= 408
        c["first"] = ds[0]["recovered"]
        c["repeat"] = sum(d["recovered"] for d in ds[1:])
        c["totals"] = {k: sum(d[k] for d in ds) for k in ds[0]}
    passed = {v: all(cells[v + "/" + m + "/pair4"]["pass"] for m in CONDITIONS) for v in ("native", MAIN)}
    return dict(cells=cells, streams=count, passed=passed)


def evaluate(out, workers):
    demand(digest(PROTOCOL) == PLAN, "late protocol mismatch")
    out.mkdir(parents=True, exist_ok=False)
    for name in ("native", MAIN):
        compile_variant(out, name)
    events = out / "events.jsonl"
    with (
        ProcessPoolExecutor(max_workers=workers) as pool,
        events.open("x", encoding="ascii", newline="\n") as f,
    ):
        for rows in pool.map(block, ((out.resolve(), r, i) for r in range(21) for i in range(20))):
            for row in rows:
                print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=f)
            if rows[0]["i"] == 19:
                print("Completed schedule", rows[0]["rep"], flush=True)
    result = summarize(events)
    demand(digest(PROTOCOL) == PLAN, "plan changed while running")
    save(out / "late-audit.json", dict(trace=digest(events), protocol=PLAN, **result))
    print("Simulation only", result["passed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    evaluate(args.output, args.workers)
