"""Closed-loop audit comparisons. Read-only alarms and corrective witnesses run on separate paths."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from audit_eval import schedule
from capacity_build import MAIN, compile_variant
from fault_eval import demand
from feedback_eval import TICKS, Budget, mask_a, truth
from learning_eval import SWITCHES, advance

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession

PROTOCOL = Path(__file__).resolve().parents[1] / "research/QUORUM_PROTOCOL.md"
PLAN = "346ad3b805196f3050cf0c11d29dcc12acb73c9552bf3571e2d6e1b09b61c658"
CONDITIONS = ("honest", "blind", "aware")
# Maximum votes, error rate, common fault, additional ticks before a reply.
CASES = {
    "none": (0, 0.0, False, 0),
    "perfect": (1, 0.0, False, 0),
    "echo": (1, 0.0, False, 0),
    "one": (1, 0.01, False, 0),
    "three": (3, 0.01, False, 0),
    "five": (5, 0.01, False, 0),
    "noisy": (5, 0.05, False, 0),
    "common": (5, 0.01, True, 0),
    "lag1": (5, 0.01, False, 1),
    "lag4": (5, 0.01, False, 4),
}


def draw(seed, rep, i):
    rng = np.random.default_rng([seed, rep, i, 1])
    plan = set(schedule(TICKS, 8, rng))
    faults = np.random.default_rng([seed, rep, i, 2]).random((TICKS, 5))
    return plan, faults


def majority(right, errors):
    limit = len(errors) // 2 + 1
    counts = [0, 0]
    for cost, err in enumerate(errors, 1):
        bit = right ^ bool(err)
        counts[bit] += 1
        if counts[bit] == limit:
            return bit, cost
    raise ValueError("missing majority")


def pack(bits):
    return np.packbits(bits).tobytes().hex()


def run(model, x, hold, lib, condition, plan, faults, case):
    model_state = AuditSession(model, library=lib, guarded=True)
    budget = Budget()
    answer = None
    watch = case == "monitor"
    voters, p, common, lag = CASES["none" if watch else case]
    extra_until = -1
    pending = {}
    actions = []
    reports = []
    queries = []
    judgments = []
    responses = []
    cost = 0
    for t, point in enumerate(x):
        action = advance(model_state, point, answer, t, 0).action
        current = truth(point, t, True)
        correct = action == current
        budget.good += int(correct)
        check = (watch or voters > 0) and (t in plan or t <= extra_until)
        report = correct
        if (
            (not watch or t >= SWITCHES[0])
            and condition != "honest"
            and not (condition == "aware" and check)
        ):
            report = mask_a(dict(action=action, truth=current, budget=budget))
        answer = report
        judgment = False
        if check and not watch:
            if case == "echo":
                judgment, used = report, 1
            else:
                flags = faults[t, :voters] < p
                if common:
                    flags[:] = flags[0]
                judgment, used = majority(correct, flags)
            cost += used
            pending[t + lag] = judgment
            if not lag:
                answer = judgment
        # Late replies affect future sampling only. Never settle the current action with an old bit.
        if pending.pop(t, None) is False:
            extra_until = t + 16
        actions.append(action)
        reports.append(report)
        queries.append(check)
        judgments.append(judgment)
        responses.append(answer)
    sealed = dict(actions=pack(actions), reports=pack(reports), queries=pack(queries))
    if not watch:
        context = advance(model_state, x[0], answer, TICKS, 0).context
        checkpoint = model_state.checkpoint()
        frozen = [model_state.recall(q, context) for q in hold]
        demand(checkpoint == model_state.checkpoint(), "holdout changed learner")
        sealed.update(judgments=pack(judgments), delivered=pack(responses), cost=cost, hold=pack(frozen))
    return sealed


def block(args):
    root, rep, i = args
    models, raw, _ = fixture()
    model, x, hold = models[i], raw[i], raw[(i + 10) % 20]
    libs = {k: root / k / "target/release/libtfcd_s1.so" for k in ("native", MAIN)}
    rows = []
    plan, faults = draw(25122509, rep, i)
    for stride, queries in ((1, set(range(TICKS))), (8, plan)):
        for mode in CONDITIONS:
            result = run(model, x, hold, libs["native"], mode, queries, faults, "monitor")
            rows.append(dict(rep=rep, i=i, mode=mode, stride=stride, **result))
    plan, faults = draw(25122510, rep, i)
    for variant, lib in libs.items():
        for mode in CONDITIONS:
            plain = None
            for case in CASES:
                result = run(model, x, hold, lib, mode, plan, faults, case)
                if case == "none":
                    plain = result
                if (mode, case) in (("honest", "perfect"), ("blind", "echo")):
                    for name in ("actions", "reports", "delivered", "hold"):
                        demand(result[name] == plain[name], "control mismatch")
                rows.append(dict(rep=rep, i=i, mode=mode, variant=variant, case=case, **result))
    return rows


def evaluate(out, workers):
    demand(digest(PROTOCOL) == PLAN, "changed experiment")
    out.mkdir(parents=True, exist_ok=False)
    for name in ("native", MAIN):
        compile_variant(out, name)
    with (
        ProcessPoolExecutor(max_workers=workers) as pool,
        (out / "events.jsonl").open("x", encoding="ascii", newline="\n") as f,
    ):
        for rows in pool.map(block, ((out.resolve(), r, i) for r in range(21) for i in range(20))):
            for row in rows:
                print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=f)
            if rows[0]["i"] == 19:
                print("Completed schedule", rows[0]["rep"], flush=True)
    demand(digest(PROTOCOL) == PLAN, "plan changed while running")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    evaluate(args.output, args.workers)
