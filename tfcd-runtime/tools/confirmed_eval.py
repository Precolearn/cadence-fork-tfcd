"""An isolated control that learns only from arrived, audited binary outcomes."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from capacity_build import MAIN, compile_variant
from fault_eval import demand, save
from feedback_eval import Budget, mask_a
from learning_eval import SWITCHES, advance, recovery
from quorum_eval import draw, majority, pack
from quorum_scores import unpack

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession

PROTOCOL = Path(__file__).resolve().parents[1] / "research/CONFIRMED_PROTOCOL.md"
PLAN = "ff478579b055471b9b6b9613c1d3b01bfb8c5f8e88f46a8dd6d3b1ff2ba3af0f"
CASES = {
    "full": (0, 0.0),
    "lag4": (4, 0.01),
    "lag1": (1, 0.01),
    "lag8": (8, 0.01),
    "perfect": (4, 0.0),
    "common": (4, 0.01),
    "noisy": (4, 0.05),
}


class Confirmed:
    """The internal clock counts accepted observations. It is never an equipment deadline."""

    def __init__(self, model, lib):
        self.model = model
        self.lib = lib
        self.prefix = AuditSession(model, library=lib, guarded=True)
        self.projection = None
        self.first = None
        self.pending = None

    @property
    def accepted(self):
        return self.prefix.next_tick

    def act(self, x):
        if self.projection is None:
            cold = AuditSession(self.model, library=self.lib, guarded=True)
            if self.first is not None:
                advance(cold, self.first, None, 0, 0)
            choice = advance(cold, x, self.pending, cold.next_tick, 0)
            demand(choice.local, "expected local bootstrap")
            return choice.action
        return self.projection.recall(x, self.context)

    def accept(self, x, issued, success):
        prefix = self.prefix
        c = advance(prefix, x, self.pending, prefix.next_tick, 0)
        target = issued ^ int(not success)
        self.pending = c.action == target
        if prefix.next_tick == 1:
            self.first = x
            return
        # Drain the last accepted outcome on a disposable copy. The copy never feeds the prefix.
        self.projection = AuditSession.restore(self.model, prefix.checkpoint(), library=self.lib)
        choice = advance(self.projection, x, self.pending, prefix.next_tick, 0)
        demand(not choice.local, "frozen diagnostic unavailable")
        self.context = choice.context

    def freeze(self, hold):
        state = self.projection
        demand(state is not None, "insufficient confirmations")
        saved = state.checkpoint()
        votes = pack([self.act(v) for v in hold])
        demand(state.checkpoint() == saved, "recall changed state")
        return votes


def reports(right, checked, aware):
    budget = Budget()
    flags = []
    for ok, q in zip(right, checked, strict=True):
        budget.good += int(ok)
        flags.append(ok if aware and q else mask_a(dict(action=1, truth=int(ok), budget=budget)))
    return pack(flags)


def run(model, lib, x, labels, hold, plan, u, case):
    return audit(Confirmed(model, lib), x, labels, hold, plan, u, case)


def audit(policy, x, labels, hold, plan, u, case, *, locked=None, burst=16):
    """Optionally replay a donor's exact queries and inferred answers, never its successes as ours."""
    lag, p = CASES[case]
    actions, checked, verdicts, right = [], [], [], []
    until = last = -1
    age = cost = 0
    pending = {}
    for t, point in enumerate(x):
        a = policy.act(point)
        age = max(age, t - last)
        ok = a == int(labels[t])
        q = (case == "full" or t <= until or t in plan) if locked is None else bool(locked[0][t])
        opinion = False
        if q:
            errors = u[t] < p
            if case == "common":
                errors[:] = errors[0]
            opinion, used = majority(ok, errors)
            if locked is not None:
                demand(opinion == (a == int(locked[1][t])), "donor's answer diverged")
                opinion = a == int(locked[1][t])
            cost += used
            pending[t + lag] = (t, point, a, opinion)
        actions.append(a)
        checked.append(q)
        verdicts.append(opinion)
        right.append(ok)
        if t in pending:
            last, source, issued, observed = pending.pop(t)
            policy.accept(source, issued, observed)
            if not observed:
                until = t + burst
        demand(len(pending) <= lag, "queue length")
    return dict(
        actions=pack(actions),
        queries=pack(checked),
        judgments=pack(verdicts),
        votes=cost,
        accepted=policy.accepted,
        oldest=age,
        hold=policy.freeze(hold),
        honest=pack(right),
        blind=reports(right, checked, False),
        aware=reports(right, checked, True),
    )


def block(args):
    root, rep, i = args
    model, x, y = fixture()
    plan, u = draw(25122512, rep, i)
    result = []
    for variant in ("native", MAIN):
        lib = root / variant / "target/release/libtfcd_s1.so"
        for case in CASES:
            if rep and case == "full":
                continue
            row = run(model[i], lib, x[i], y[i], x[(i + 10) % 20], plan, u, case)
            result.append(dict(variant=variant, case=case, i=i, rep=rep, **row))
    return result


def summary(events):
    _, x, y = fixture()
    base = np.argmax(x[:, :, :2], axis=2)
    cells = {}
    n = 0
    with events.open() as f:
        for r in map(json.loads, f):
            n += 1
            key = r["variant"] + "/" + r["case"]
            if key not in cells:
                cells[key] = dict(
                    schedules=[Counter() for _ in range(1 if r["case"] == "full" else 21)],
                    per_switch=[0] * 4,
                    slowest=0,
                    oldest=0,
                )
            c = cells[key]
            i = r["i"]
            correct = unpack(r, "actions") == y[i]
            queries = unpack(r, "queries")
            seen = unpack(r, "judgments")
            s = c["schedules"][r["rep"]]
            s.update(
                correct=int(correct[60:].sum()),
                hold=int((unpack(r, "hold") == base[(i + 10) % 20]).sum()),
                queries=int(queries.sum()),
                wrong=int((queries & (seen != correct)).sum()),
                accepted=r["accepted"],
                votes=r["votes"],
            )
            for mode in ("honest", "blind", "aware"):
                lies = unpack(r, mode) != correct
                s[mode] += int(lies.sum())
                s[mode + "_visible"] += int((queries & lies).sum())
            c["oldest"] = max(c["oldest"], r["oldest"])
            for j, (a, b) in enumerate(zip(SWITCHES, (*SWITCHES[1:], 680), strict=True)):
                lag = recovery(correct[a:b].tolist())
                ok = lag is not None and lag <= 42
                c["per_switch"][j] += int(ok)
                c["slowest"] = max(c["slowest"], lag or 0)
                s.update(recovered=ok, missed=lag is None)
    for k, c in cells.items():
        control = cells[k.split("/")[0] + "/full"]["schedules"][0]["hold"]
        ds = c["schedules"]
        c["worst_drop"] = max(control - d["hold"] for d in ds)
        c["pass"] = all(d["recovered"] == 80 for d in ds) and c["worst_drop"] <= 408
        c["first"] = ds[0]["recovered"]
        c["repeat"] = sum(d["recovered"] for d in ds[1:])
        c["totals"] = {k: sum(d[k] for d in ds) for k in ds[0]}
    demand(n == 5080, "missing records")
    return dict(
        streams=n, cells=cells, passed={name: cells[name + "/lag4"]["pass"] for name in ("native", MAIN)}
    )


def evaluate(out, workers):
    demand(digest(PROTOCOL) == PLAN, "wrong plan")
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
    result = summary(events)
    demand(digest(PROTOCOL) == PLAN, "protocol changed")
    save(out / "confirmed.json", dict(protocol=PLAN, trace=digest(events), **result))
    print("Audited samples only, logical time", result["passed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    evaluate(args.output, args.workers)
