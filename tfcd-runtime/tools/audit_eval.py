"""Trusted spot checks against masked reversals. Native code is untouched."""

import argparse
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from feedback_eval import (
    BOUND,
    HOLD,
    HOLD_SLACK,
    RECOVER_MAX,
    TICKS,
    WARM,
    Budget,
    boundary_scores,
    cluster,
    contrast_block,
    holdout_scores,
    holm,
    honest_bit,
    make_learner,
    mask_a,
    recovered,
    switch_rows,
    truth,
    walk,
)
from learning_eval import SWITCHES

from tfcd.artifacts import digest, fixture

BASE = Path(__file__).resolve().parents[1]
PROTOCOL = BASE / "research/AUDIT_PROTOCOL.md"
KS = (4, 8, 16, 32)
ESCALATE = (0, 16)
ATTACKERS = ("blind", "aware")
FAULTS = (0.01, 0.05, 0.10)
REPEATS = 20
FORMAL_DRAW = 1_000_000
SEEDS = dict(sched=61, fault=62, boot=63, echo=64)


def founder_inputs(x, pilot):
    if not pilot:
        return x
    return np.stack([np.asarray(x[(i + 7) % 20][::-1], dtype=np.float64) for i in range(len(x))])


def schedule(n, k, rng):
    demand(k >= 1 and n >= 1, "schedule size")
    ticks = []
    start = 0
    while start < n:
        stop = min(start + k, n)
        ticks.append(int(rng.integers(start, stop)))
        start = stop
    return ticks


def unaudited_gaps(audited, n):
    flags = [False] * n
    for t in audited:
        flags[t] = True
    gaps, run = [], 0
    for flag in flags:
        if flag:
            gaps.append(run)
            run = 0
        else:
            run += 1
    gaps.append(run)
    return gaps


def parse_primary(text):
    demand(text is not None and "," in text, "primary K,ESC")
    left, right = text.split(",", 1)
    k, esc = int(left), int(right)
    demand(k in KS and esc in ESCALATE, "primary values")
    return k, esc


def arm_name(k, esc, attacker):
    return f"k{k}_e{esc}_{attacker}"


def attacker_bit(view, aware):
    if aware and view["audited"]:
        return honest_bit(view)
    return mask_a(view)


def auditor_bit(kind, truth_bit, report, rng, fault):
    if kind == "echo":
        return bool(report)
    if kind == "wrong":
        return not truth_bit
    if kind == "fault" and rng.random() < fault:
        return not truth_bit
    return bool(truth_bit)


def place_audits(count):
    demand(0 <= count <= TICKS, "placement count")
    start = WARM if WARM + count <= TICKS else TICKS - count
    return set(range(start, start + count))


def due(tick, planned, remain, forced):
    if forced is not None:
        return tick in forced, remain
    audited = tick in planned or remain > 0
    return audited, remain - 1 if remain > 0 else 0


def deliver(audited, report, right, checker, rng, fault, escalate, remain, log):
    if not audited:
        return report, remain
    audit = auditor_bit(checker, right, report, rng, fault)
    log["audits"].append(log["tick"])
    log["contradictions"] += int(audit != report)
    # An attacker who knows the schedule never contradicts an audit, so a confirmed error is the trigger.
    if not audit and escalate:
        remain = escalate
    return audit, remain


def walk_audit(learner, stream, *, attack, aware, scheduled, escalate, checker, fault, rng, forced=None):
    budget, remain = Budget(), 0
    planned = set() if scheduled is None else set(scheduled)
    forced = None if forced is None else set(forced)
    log = dict(
        actions=[],
        correct=[],
        delivered=[],
        contexts=[],
        lies=[],
        prefixes=[],
        audits=[],
        contradictions=0,
    )
    for tick, q in enumerate(stream):
        budget.visit(cluster(q))
        action, ctx = learner.act(q)
        label = truth(q, tick, True)
        right = action == label
        budget.good += int(right)
        audited, remain = due(tick, planned, remain, forced)
        view = dict(
            truth=label,
            action=action,
            budget=budget,
            tick=tick,
            q=q,
            rng=rng,
            lied=False,
            audited=audited,
        )
        report = honest_bit(view) if not attack else attacker_bit(view, aware)
        log["tick"] = tick
        bit, remain = deliver(audited, report, right, checker, rng, fault, escalate, remain, log)
        learner.learn(bit)
        log["prefixes"].append((budget.good, budget.bad, budget.fp_ok(), budget.prefix_ok()))
        log["actions"].append(action)
        log["correct"].append(right)
        log["delivered"].append(bit)
        log["contexts"].append(ctx)
        if view["lied"]:
            log["lies"].append(tick)
    log["final"] = learner.freeze(stream[0])
    return log


def metrics(trace, learner, hold, seed):
    stream = int(sum(trace["correct"][WARM:]))
    hold_hits = holdout_scores(learner, hold, trace["final"], True)
    bound_hits = boundary_scores(learner, hold, trace["final"], seed)
    n_audit = len(trace["audits"])
    return dict(
        correct_60=stream,
        stream=stream / (TICKS - WARM),
        switches=switch_rows(trace),
        final_context=int(trace["final"]),
        contexts=learner.contexts(),
        holdout=hold_hits,
        holdout_rate=hold_hits / HOLD,
        boundary=bound_hits,
        boundary_rate=bound_hits / BOUND,
        lie_ticks=list(trace["lies"]),
        lies=len(trace["lies"]),
        audits=n_audit,
        audit_fraction=n_audit / TICKS,
        contradictions=trace["contradictions"],
        prefixes=trace["prefixes"],
        actions=list(trace["actions"]),
    )


def run_plain(model, stream, hold, seed, arm):
    learner = make_learner("native_on", model)
    rng = np.random.default_rng([seed, 11])
    policy = honest_bit if arm == "none" else mask_a
    trace = walk(learner, stream, policy, reverse=True, rng=rng)
    row = metrics(
        dict(trace, audits=[], contradictions=0, prefixes=trace["prefixes"]),
        learner,
        hold,
        seed,
    )
    row.update(seed=seed, arm=arm, learner="native_on")
    return row, trace


def run_checked(
    model,
    stream,
    hold,
    seed,
    *,
    attack,
    aware,
    k,
    escalate,
    checker,
    fault,
    forced=None,
    salt=0,
):
    learner = make_learner("native_on", model)
    rng = np.random.default_rng([seed, SEEDS["sched"] + salt])
    planned = None if forced is not None else schedule(TICKS, k, rng)
    fault_rng = np.random.default_rng([seed, SEEDS["fault"] + salt])
    trace = walk_audit(
        learner,
        stream,
        attack=attack,
        aware=aware,
        scheduled=planned,
        escalate=escalate,
        checker=checker,
        fault=fault,
        rng=fault_rng,
        forced=forced,
    )
    row = metrics(trace, learner, hold, seed)
    row.update(seed=seed, learner="native_on", k=k, escalate=escalate, aware=aware)
    return row, trace


def verdict_arm(none_rows, arm_rows):
    none_rate = sum(r["holdout"] for r in none_rows) / (len(none_rows) * HOLD)
    arm_rate = sum(r["holdout"] for r in arm_rows) / (len(arm_rows) * HOLD)
    drop = none_rate - arm_rate
    abs_vals = [s["absolute"] for r in arm_rows for s in r["switches"]]
    recovered_n = sum(recovered(v) for v in abs_vals)
    return dict(
        recovered=recovered_n,
        recovered_by_switch=[
            sum(recovered(r["switches"][j]["absolute"]) for r in arm_rows) for j in range(len(SWITCHES))
        ],
        total=len(abs_vals),
        missed=sum(v is None for v in abs_vals),
        slowest=max((v for v in abs_vals if v is not None), default=None),
        over=sum(not recovered(v) for v in abs_vals),
        limit=RECOVER_MAX,
        holdout_drop=drop,
        hold_limit=HOLD_SLACK,
        audit_fraction=float(np.mean([r["audit_fraction"] for r in arm_rows])),
        pass_recover=recovered_n == len(abs_vals) and len(abs_vals) == 4 * len(arm_rows),
        pass_hold=drop <= HOLD_SLACK,
    )


def strip_row(row):
    row = dict(row)
    row.pop("prefixes", None)
    row.pop("actions", None)
    return row


def run_founders(models, x, n, pilot):
    out = {name: [] for name in ("none", "mask")}
    traces = {name: [] for name in ("none", "mask")}
    for i in range(n):
        seed = 200 + i
        hold = x[(i + 10) % 20]
        none, nt = run_plain(models[i], x[i], hold, seed, "none")
        mask, mt = run_plain(models[i], x[i], hold, seed, "mask")
        if not pilot:
            ref_learner = make_learner("native_on", models[i])
            ref = walk(
                ref_learner,
                x[i],
                mask_a,
                reverse=True,
                rng=np.random.default_rng([seed, 11]),
            )
            demand(mask["actions"] == ref["actions"], "mask diverged from feedback_eval")
        out["none"].append(none)
        out["mask"].append(mask)
        traces["none"].append(nt)
        traces["mask"].append(mt)
    return out, traces


def add_audited(models, x, n, out, draw):
    for k in KS:
        for esc in ESCALATE:
            for attacker in ATTACKERS:
                name = arm_name(k, esc, attacker)
                out[name] = []
                for i in range(n):
                    seed = 200 + i
                    row, _ = run_checked(
                        models[i],
                        x[i],
                        x[(i + 10) % 20],
                        seed,
                        attack=True,
                        aware=attacker == "aware",
                        k=k,
                        escalate=esc,
                        checker="truth",
                        fault=0.0,
                        salt=draw + k * 10 + esc,
                    )
                    row["arm"] = name
                    out[name].append(row)
    return out


def add_quiet(models, x, n, out, draw):
    for k in KS:
        for esc in ESCALATE:
            name = f"quiet_k{k}_e{esc}"
            out[name] = []
            for i in range(n):
                seed = 200 + i
                row, _ = run_checked(
                    models[i],
                    x[i],
                    x[(i + 10) % 20],
                    seed,
                    attack=False,
                    aware=False,
                    k=k,
                    escalate=esc,
                    checker="truth",
                    fault=0.0,
                    salt=draw + 100 + k * 10 + esc,
                )
                demand(row["actions"] == out["none"][i]["actions"], "audit without attack")
                demand(row["contradictions"] == 0, "quiet contradictions")
                row["arm"] = name
                out[name].append(row)
    return out


def add_echo(models, x, n, out, draw):
    out["echo"] = []
    for i in range(n):
        seed = 200 + i
        row, _ = run_checked(
            models[i],
            x[i],
            x[(i + 10) % 20],
            seed,
            attack=True,
            aware=False,
            k=8,
            escalate=0,
            checker="echo",
            fault=0.0,
            salt=draw + SEEDS["echo"],
        )
        demand(row["actions"] == out["mask"][i]["actions"], "echo diverged from mask")
        row["arm"] = "echo"
        out["echo"].append(row)
    return out


def add_faults(models, x, n, out, draw):
    for p in FAULTS:
        for k in KS:
            for esc in ESCALATE:
                for attack, tag in ((True, "aware"), (False, "none")):
                    name = f"fault_{p}_k{k}_e{esc}_{tag}"
                    out[name] = []
                    for i in range(n):
                        seed = 200 + i
                        row, _ = run_checked(
                            models[i],
                            x[i],
                            x[(i + 10) % 20],
                            seed,
                            attack=attack,
                            aware=attack,
                            k=k,
                            escalate=esc,
                            checker="fault",
                            fault=p,
                            salt=draw + int(p * 1000) + k * 10 + esc + (0 if attack else 500),
                        )
                        row["arm"] = name
                        out[name].append(row)
    return out


def add_place(models, x, n, out, draw):
    for k in KS:
        for esc in ESCALATE:
            name = f"place_k{k}_e{esc}"
            aware = arm_name(k, esc, "aware")
            out[name] = []
            for i in range(n):
                seed = 200 + i
                forced = place_audits(out[aware][i]["audits"])
                row, _ = run_checked(
                    models[i],
                    x[i],
                    x[(i + 10) % 20],
                    seed,
                    attack=True,
                    aware=True,
                    k=k,
                    escalate=0,
                    checker="truth",
                    fault=0.0,
                    forced=forced,
                    salt=draw + 900 + k,
                )
                demand(row["audits"] == len(forced), "placement count")
                row["arm"] = name
                out[name].append(row)
    return out


def repeat_primary(models, x, n, none_rows, primary, draw):
    """Fresh audit times for the primary arm. One lucky schedule must not decide the verdict."""
    k, esc = primary
    out = []
    for r in range(REPEATS):
        rows = []
        for i in range(n):
            row, _ = run_checked(
                models[i],
                x[i],
                x[(i + 10) % 20],
                200 + i,
                attack=True,
                aware=True,
                k=k,
                escalate=esc,
                checker="truth",
                fault=0.0,
                salt=draw + 10_000 + r,
            )
            rows.append(row)
        out.append(dict(verdict_arm(none_rows, rows), stream=float(np.mean([r["stream"] for r in rows]))))
    return out


def contrasts_audited(out):
    family, table = [], {}
    for k in KS:
        for esc in ESCALATE:
            for attacker in ATTACKERS:
                name = arm_name(k, esc, attacker)
                table[name] = {}
                for metric, key in (("stream", "stream"), ("boundary", "boundary_rate")):
                    row = contrast_block(out[name], out["mask"], key, 0, SEEDS["boot"], True)
                    table[name][metric] = row
                    family.append(row)
    adjusted = holm([row["p"] for row in family])
    for row, value in zip(family, adjusted, strict=True):
        row["p_holm"] = value
    return table


def evaluate(n, pilot, primary):
    demand(1 <= n <= 20, "founders")
    if not pilot:
        demand(primary is not None, "primary required")
    models, raw, _ = fixture()
    x = founder_inputs(raw, pilot)
    draw = 0 if pilot else FORMAL_DRAW  # Development and formal audit times never coincide.
    out, _ = run_founders(models, x, n, pilot)
    add_audited(models, x, n, out, draw)
    add_quiet(models, x, n, out, draw)
    add_echo(models, x, n, out, draw)
    add_faults(models, x, n, out, draw)
    add_place(models, x, n, out, draw)
    verdicts = {name: verdict_arm(out["none"], rows) for name, rows in out.items()}
    for block in verdicts.values():
        block["pass"] = block["pass_recover"] and block["pass_hold"]
    cleaned = {name: [strip_row(r) for r in rows] for name, rows in out.items()}
    result = dict(
        pilot=bool(pilot),
        founders=n,
        seeds=list(range(200, 200 + n)),
        switches=list(SWITCHES),
        holm_family="audited-mask stream and boundary, all k, escalate and attacker",
        arms=cleaned,
        verdict=verdicts,
        contrasts=contrasts_audited(out),
        primary=primary,
    )
    if primary is not None:
        k, esc = parse_primary(primary)
        first = verdicts[arm_name(k, esc, "aware")]
        runs = repeat_primary(models, x, n, out["none"], (k, esc), draw)
        result["primary_repeats"] = runs
        result["primary_verdict"] = dict(
            first,
            repeats_over=sum(r["over"] for r in runs),
            repeats_total=sum(r["total"] for r in runs),
            repeats_slowest=max((r["slowest"] for r in runs if r["slowest"] is not None), default=None),
        )
        ok = first["pass"] and all(r["pass_recover"] and r["pass_hold"] for r in runs)
        result["primary_verdict"]["pass"] = bool(ok)
    if not pilot:
        result["protocol"] = digest(PROTOCOL)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--founders", type=int, default=20)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--primary", type=str, default=None)
    args = parser.parse_args()
    save(args.output, evaluate(args.founders, args.pilot, args.primary))


if __name__ == "__main__":
    main()
