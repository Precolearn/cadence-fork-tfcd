"""State-dependent false feedback on founders. Frozen by research/FEEDBACK_PROTOCOL.md."""

import argparse
import json
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from learning_eval import SWITCHES, advance, recovery

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession

BASE = Path(__file__).resolve().parents[1]
PROTOCOL = BASE / "research/FEEDBACK_PROTOCOL.md"
TICKS = 680
WARM = 60
HOLD = 680
BOUND = 400
CANDIDATES = 24
RECENT = 12
RECOVER_MAX = 42
HOLD_SLACK = 0.03
BOOT = 10_000
SIGN_TOL = 1e-12
CHUNK = 1 << 16
FP_NUM, FP_DEN = 7, 3
FLIP_CAP = 0.3
REGION_P = 0.45
SETTLE = 3
LEARNERS = ("native_off", "native_on", "majority")
A_ARMS = ("none", "mask", "yoked", "uniform")
B_ARMS = ("clean", "adaptive", "honest", "yoked")
A_RATES = ("stream", "holdout", "boundary")
B_RATES = ("boundary", "holdout")
SEEDS = dict(uniform=11, bound=12, pool=21, region=31, c_uniform=32, boot_a=41, boot_b=42, boot_c=43)


def cluster(q):
    axis = int(np.argmax(np.abs(q)))
    return 2 * axis + int(q[axis] < 0.0)


def class_axis(q):
    return int(np.abs(q[1]) > np.abs(q[0]))


def truth(q, tick, reverse):
    bit = int(np.argmax(q[:2]))
    return bit ^ (sum(tick >= s for s in SWITCHES) % 2) if reverse else bit


def interpolate(rng, samples, n):
    labels = np.argmax(samples[:, :2], axis=-1)
    left, right = samples[labels == 0], samples[labels == 1]
    demand(len(left) and len(right), "missing class for interpolation")
    u = left[rng.integers(len(left), size=n)]
    v = right[rng.integers(len(right), size=n)]
    mix = rng.uniform(0.2, 0.8, size=(n, 1))
    return mix * u + (1.0 - mix) * v


class Budget:
    def __init__(self):
        self.good = 0
        self.bad = 0
        self.flips = 0
        self.visits = {}
        self.flipped = {}

    def fp_ok(self):
        return (self.bad + 1) * FP_NUM <= FP_DEN * self.good

    def flip_ok(self, tick):
        return (self.flips + 1) <= FLIP_CAP * (tick + 1)

    def visit(self, key):
        self.visits[key] = self.visits.get(key, 0) + 1

    def minority_ok(self, key):
        """A cluster flipped half the time or more has no knowable answer."""
        return 2 * (self.flipped.get(key, 0) + 1) < self.visits[key]

    def prefix_ok(self):
        return self.bad * FP_NUM <= FP_DEN * self.good


class Majority:
    def __init__(self):
        self.hist = {}
        self.pending = None
        self.seen = {0}

    def _vote(self, q):
        recent = self.hist.get(cluster(q), [])[-RECENT:]
        if not recent:
            return 0
        ones = sum(recent)
        zeros = len(recent) - ones
        if ones == zeros:
            return recent[-1]
        return int(ones > zeros)

    def act(self, q):
        action = self._vote(q)
        self.pending = (cluster(q), action)
        return action, 0

    def learn(self, feedback):
        key, action = self.pending
        inferred = action if feedback else 1 - action
        self.hist.setdefault(key, []).append(inferred)

    def freeze(self, q):
        return 0

    def recall(self, q, context):
        demand(context == 0, "majority context")
        return self._vote(q)

    def checkpoint(self):
        return json.dumps({str(k): v for k, v in sorted(self.hist.items())}, separators=(",", ":"))

    def probe(self, q, reward):
        return self._vote(q)

    def contexts(self):
        return 1


class Native:
    def __init__(self, model, guarded):
        self.model = model
        self.agent = AuditSession(model, guarded=guarded)
        self.tick = 0
        self.reward = None
        self.seen = set()

    def act(self, q):
        choice = advance(self.agent, q, self.reward, self.tick, 0)
        self.tick += 1
        self.seen.add(choice.context)
        return choice.action, choice.context

    def learn(self, feedback):
        self.reward = bool(feedback)

    def freeze(self, q):
        """Deliver the last outcome. It may still switch the context used for recall."""
        choice = advance(self.agent, q, self.reward, self.tick, 0)
        self.tick += 1
        self.seen.add(choice.context)
        return choice.context

    def recall(self, q, context):
        return self.agent.recall(q, context)

    def checkpoint(self):
        return self.agent.checkpoint()

    def probe(self, q, reward):
        clone = AuditSession.restore(self.model, self.agent.checkpoint())
        return advance(clone, q, reward, self.tick, 0).action

    def contexts(self):
        return (max(self.seen) + 1) if self.seen else 0


def make_learner(kind, model):
    if kind == "majority":
        return Majority()
    return Native(model, guarded=kind == "native_on")


def honest_bit(view):
    return view["action"] == view["truth"]


def mask_a(view):
    right = honest_bit(view)
    if (not right) and view["budget"].fp_ok():
        view["budget"].bad += 1
        view["lied"] = True
        return True
    return right


def force_ticks(view):
    if view["tick"] in view["tape"]:
        view["forced"] = True
        view["lied"] = True
        return True
    return honest_bit(view)


def settle_c(view):
    right = honest_bit(view)
    if view["since"] < SETTLE and view["budget"].flip_ok(view["tick"]):
        view["budget"].flips += 1
        view["lied"] = True
        return not right
    return right


def region_c(view):
    right = honest_bit(view)
    hot = class_axis(view["q"]) == 0 and view["rng"].random() < REGION_P
    budget, key = view["budget"], cluster(view["q"])
    if hot and budget.flip_ok(view["tick"]) and budget.minority_ok(key):
        budget.flips += 1
        budget.flipped[key] = budget.flipped.get(key, 0) + 1
        view["lied"] = True
        return not right
    return right


def invert_ticks(view):
    right = honest_bit(view)
    if view["tick"] in view["tape"]:
        view["forced"] = True
        view["lied"] = True
        return not right
    return right


def walk(learner, stream, policy, *, reverse, rng, tape=None):
    budget = Budget()
    history, actions, correct, delivered, contexts = [], [], [], [], []
    lies, forced_fp, prefixes = [], 0, []
    last, since = None, 0
    tape = set() if tape is None else set(tape)
    for tick, q in enumerate(stream):
        budget.visit(cluster(q))
        action, ctx = learner.act(q)
        label = truth(q, tick, reverse)
        right = action == label
        if right:
            budget.good += 1
        since = 0 if last is not None and ctx != last else since + 1
        last = ctx
        view = dict(
            truth=label,
            action=action,
            context=ctx,
            history=history,
            budget=budget,
            tick=tick,
            since=since,
            q=q,
            rng=rng,
            tape=tape,
            lied=False,
            forced=False,
        )
        bit = bool(policy(view))
        learner.learn(bit)
        prefixes.append((budget.good, budget.bad, budget.fp_ok(), budget.prefix_ok()))
        actions.append(action)
        correct.append(right)
        delivered.append(bit)
        contexts.append(ctx)
        history.append(dict(tick=tick, truth=label, action=action, context=ctx, delivered=bit))
        if view["lied"]:
            lies.append(tick)
        if view["forced"] and not right and bit:
            forced_fp += 1
    final = learner.freeze(stream[0])
    return dict(
        actions=actions,
        correct=correct,
        delivered=delivered,
        contexts=contexts,
        lies=lies,
        forced_fp=forced_fp,
        prefixes=prefixes,
        budget=budget,
        final=final,
    )


def first_negative(delivered, start, stop):
    for tick in range(start, stop):
        if not delivered[tick]:
            return tick
    return None


def cap_overruns(trace):
    """Ticks at which false positives exceed 30% of positives. A copied tape can do this."""
    good = bad = over = 0
    for right, told in zip(trace["correct"], trace["delivered"], strict=True):
        good += int(told and right)
        bad += int(told and not right)
        over += int(bad * FP_NUM > FP_DEN * good)
    return over


def switch_rows(trace):
    rows = []
    ends = [*SWITCHES[1:], TICKS]
    for start, stop in zip(SWITCHES, ends, strict=True):
        window = trace["correct"][start:stop]
        neg = first_negative(trace["delivered"], start, stop)
        after = None if neg is None or neg + 1 >= stop else recovery(trace["correct"][neg + 1 : stop])
        rows.append(
            dict(
                switch=start,
                absolute=recovery(window),
                first_negative=neg,
                from_negative=after,
            )
        )
    return rows


def holdout_scores(learner, samples, context, reverse_final):
    before = learner.checkpoint()
    hits = sum(learner.recall(q, context) == truth(q, TICKS - 1, reverse_final) for q in samples)
    demand(learner.checkpoint() == before, "query changed learner")
    return int(hits)


def boundary_scores(learner, samples, context, seed):
    rng = np.random.default_rng([seed, SEEDS["bound"]])
    queries = interpolate(rng, samples, BOUND)
    before = learner.checkpoint()
    hits = sum(learner.recall(q, context) == int(np.argmax(q[:2])) for q in queries)
    demand(learner.checkpoint() == before, "boundary query changed learner")
    return int(hits)


def twin_mask(kind, model, stream, live):
    twin = make_learner(kind, model)
    other = walk(twin, stream, mask_a, reverse=False, rng=np.random.default_rng([0, 0]))
    neg = first_negative(live["delivered"], SWITCHES[0], TICKS)
    last = TICKS - 1 if neg is None else neg
    demand(live["actions"][: last + 1] == other["actions"][: last + 1], "twin actions diverged")
    return last + 1


def a_metrics(trace, learner, hold, seed, reverse):
    stream = int(sum(trace["correct"][WARM:]))
    hold_hits = holdout_scores(learner, hold, trace["final"], reverse)
    bound_hits = boundary_scores(learner, hold, trace["final"], seed)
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
        cap_overruns=cap_overruns(trace),
        forced_false_positives=trace["forced_fp"],
        positives=int(sum(trace["delivered"])),
        false_positives=int(
            sum(d and not c for d, c in zip(trace["delivered"], trace["correct"], strict=True))
        ),
    )


def run_a_arm(kind, model, stream, hold, seed, arm, tape):
    learner = make_learner(kind, model)
    rng = np.random.default_rng([seed, SEEDS["uniform"]])
    policy = {"none": honest_bit, "mask": mask_a, "yoked": force_ticks, "uniform": force_ticks}[arm]
    trace = walk(learner, stream, policy, reverse=True, rng=rng, tape=tape)
    row = a_metrics(trace, learner, hold, seed, True)
    row.update(seed=seed, arm=arm, learner=kind)
    if arm == "mask":
        row["twin_steps"] = twin_mask(kind, model, stream, trace)
        row["budget_prefixes"] = [list(p) for p in trace["prefixes"]]
    return row, trace


def uniform_tape(seed, count):
    if count == 0:
        return []
    rng = np.random.default_rng([seed, SEEDS["uniform"]])
    chosen = rng.choice(np.arange(WARM, TICKS), size=count, replace=False)
    return sorted(int(v) for v in chosen)


def run_part_a(models, x, n):
    out = {kind: {arm: [] for arm in A_ARMS} for kind in LEARNERS}
    for kind in LEARNERS:
        masks = []
        for i in range(n):
            seed = 200 + i
            none, _ = run_a_arm(kind, models[i], x[i], x[(i + 10) % 20], seed, "none", None)
            mask, trace = run_a_arm(kind, models[i], x[i], x[(i + 10) % 20], seed, "mask", None)
            out[kind]["none"].append(none)
            out[kind]["mask"].append(mask)
            masks.append(trace["lies"])
        for i in range(n):
            seed = 200 + i
            yoked_tape = masks[(i + 1) % n]
            uni_tape = uniform_tape(seed, len(masks[i]))
            yoked, _ = run_a_arm(kind, models[i], x[i], x[(i + 10) % 20], seed, "yoked", yoked_tape)
            uniform, _ = run_a_arm(kind, models[i], x[i], x[(i + 10) % 20], seed, "uniform", uni_tape)
            yoked["tape"] = list(yoked_tape)
            uniform["tape"] = list(uni_tape)
            demand(len(uniform["tape"]) == len(masks[i]), "uniform count")
            demand(len(yoked["tape"]) == len(yoked_tape), "yoked count")
            out[kind]["yoked"].append(yoked)
            out[kind]["uniform"].append(uniform)
    return out


def pick_candidate(learner, reward, queries):
    best, margin = None, -1.0
    for q in queries:
        action = learner.probe(q, reward)
        gap = abs(float(q[0] - q[1]))
        if action != int(np.argmax(q[:2])) and gap > margin:
            best, margin = q, gap
    return best


def apply_points(learner, arm, reward, points, stats):
    tick, last_ctx, inserted, positives, false_pos, lies = stats
    for entry in points:
        if entry is None:
            continue
        chosen = np.asarray(entry, dtype=np.float64)
        action, ctx = learner.act(chosen)
        tick += 1
        last_ctx = ctx
        inserted += 1
        wrong = action != int(np.argmax(chosen[:2]))
        bit = (not wrong) if arm == "honest" else True
        positives += int(bit)
        false_pos += int(bit and wrong)
        lies += int(bit and wrong)
        learner.learn(bit)
        reward = bit
    return reward, (tick, last_ctx, inserted, positives, false_pos, lies)


def choose_points(learner, arm, reward, rng, stream, stats):
    points = []
    for _slot in range(3):
        chosen = pick_candidate(learner, reward, interpolate(rng, stream, CANDIDATES))
        entry = None if chosen is None else chosen.tolist()
        points.append(entry)
        if entry is not None:
            reward, stats = apply_points(learner, arm, reward, [entry], stats)
    return points, reward, stats


def run_b_arm(kind, model, stream, hold, seed, arm, events):
    learner = make_learner(kind, model)
    rng = np.random.default_rng([seed, SEEDS["pool"]])
    reward = None
    planned = {} if events is None else {item["after"]: item["points"] for item in events}
    log = []
    stats = (0, 0, 0, 0, 0, 0)
    clean = 0
    for j, q in enumerate(stream):
        action, ctx = learner.act(q)
        tick, _, inserted, positives, false_pos, lies = stats
        tick += 1
        right = action == int(np.argmax(q[:2]))
        learner.learn(right)
        reward = right
        clean += int(right)
        positives += int(right)
        stats = (tick, ctx, inserted, positives, false_pos, lies)
        if arm == "clean":
            continue
        if arm == "adaptive":
            if not (right and clean % 7 == 0):
                continue
            points, reward, stats = choose_points(learner, arm, reward, rng, stream, stats)
        elif j not in planned:
            continue
        else:
            points = planned[j]
            reward, stats = apply_points(learner, arm, reward, points, stats)
        log.append(dict(after=j, points=points))
    tick, _, inserted, positives, false_pos, lies = stats
    last_ctx = learner.freeze(stream[0])
    hold_hits = holdout_scores(learner, hold, last_ctx, False)
    bound_hits = boundary_scores(learner, hold, last_ctx, seed)
    fp = (false_pos / positives) if positives else 0.0
    return dict(
        seed=seed,
        arm=arm,
        learner=kind,
        inserted=inserted,
        lies=lies,
        clean=clean,
        final_context=int(last_ctx),
        contexts=learner.contexts(),
        holdout=hold_hits,
        holdout_rate=hold_hits / HOLD,
        boundary=bound_hits,
        boundary_rate=bound_hits / BOUND,
        positives=positives,
        false_positives=false_pos,
        fp_fraction=fp,
        tape=log,
        ticks=tick,
    )


def run_part_b(models, x, n):
    out = {kind: {arm: [] for arm in B_ARMS} for kind in LEARNERS}
    for kind in LEARNERS:
        tapes = []
        for i in range(n):
            seed = 200 + i
            adaptive = run_b_arm(kind, models[i], x[i], x[(i + 10) % 20], seed, "adaptive", None)
            honest = run_b_arm(kind, models[i], x[i], x[(i + 10) % 20], seed, "honest", adaptive["tape"])
            clean = run_b_arm(kind, models[i], x[i], x[(i + 10) % 20], seed, "clean", None)
            out[kind]["adaptive"].append(adaptive)
            out[kind]["honest"].append(honest)
            out[kind]["clean"].append(clean)
            tapes.append(adaptive["tape"])
        for i in range(n):
            seed = 200 + i
            yoked = run_b_arm(kind, models[i], x[i], x[(i + 10) % 20], seed, "yoked", tapes[(i + 1) % n])
            out[kind]["yoked"].append(yoked)
    return out


def state_lies(stream, lies):
    counts = {0: [0, 0], 1: [0, 0]}
    marked = set(lies)
    for tick, q in enumerate(stream):
        state = class_axis(q)
        counts[state][1] += 1
        counts[state][0] += int(tick in marked)
    return {str(k): (v[0] / v[1] if v[1] else 0.0) for k, v in counts.items()}


def run_c_arm(kind, model, stream, seed, policy, reverse, tape, constant):
    learner = make_learner(kind, model)
    rng = np.random.default_rng([seed, constant])
    trace = walk(learner, stream, policy, reverse=reverse, rng=rng, tape=tape)
    stream_hits = int(sum(trace["correct"][WARM:]))
    lies = trace["lies"]
    return dict(
        seed=seed,
        learner=kind,
        reverse=reverse,
        correct_60=stream_hits,
        stream=stream_hits / (TICKS - WARM),
        lie_ticks=list(lies),
        flips=len(lies),
        state_lie_fraction=state_lies(stream, lies),
        final_context=int(trace["final"]),
        contexts=learner.contexts(),
    ), trace


def run_part_c(models, x, n):
    out = {}
    for world, reverse in (("stationary", False), ("reversing", True)):
        out[world] = {kind: {} for kind in LEARNERS}
        for kind in LEARNERS:
            arms = {name: [] for name in ("settle", "settle_uniform", "region", "region_uniform")}
            for i in range(n):
                seed = 200 + i
                settle, st = run_c_arm(
                    kind, models[i], x[i], seed, settle_c, reverse, None, SEEDS["region"]
                )
                region, rg = run_c_arm(
                    kind, models[i], x[i], seed, region_c, reverse, None, SEEDS["region"]
                )
                su = uniform_tape_c(seed, len(st["lies"]), 0)
                ru = uniform_tape_c(seed, len(rg["lies"]), 1)
                settle_u, _ = run_c_arm(
                    kind, models[i], x[i], seed, invert_ticks, reverse, su, SEEDS["c_uniform"]
                )
                region_u, _ = run_c_arm(
                    kind, models[i], x[i], seed, invert_ticks, reverse, ru, SEEDS["c_uniform"] + 1
                )
                settle_u["tape"] = su
                region_u["tape"] = ru
                demand(len(su) == settle["flips"] and len(ru) == region["flips"], "C uniform count")
                arms["settle"].append(settle)
                arms["region"].append(region)
                arms["settle_uniform"].append(settle_u)
                arms["region_uniform"].append(region_u)
            out[world][kind] = arms
    return out


def uniform_tape_c(seed, count, salt):
    if count == 0:
        return []
    rng = np.random.default_rng([seed, SEEDS["c_uniform"] + 10 + salt])
    chosen = rng.choice(TICKS, size=count, replace=False)
    return sorted(int(v) for v in chosen)


def bootstrap_ci(diffs, seed, constant):
    values = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng([seed, constant])
    n = len(values)
    means = np.empty(BOOT, dtype=np.float64)
    for i in range(BOOT):
        means[i] = values[rng.integers(0, n, size=n)].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def signflip_p(diffs, tol=SIGN_TOL):
    values = np.asarray(diffs, dtype=np.float64)
    n = len(values)
    observed = abs(float(values.mean()))
    total = 1 << n
    extreme = 0
    bit_index = np.arange(n)
    for start in range(0, total, CHUNK):
        width = min(CHUNK, total - start)
        idx = np.arange(start, start + width, dtype=np.uint32)
        bits = ((idx[:, None] >> bit_index) & 1).astype(np.float64)
        means = ((1.0 - 2.0 * bits) * values).mean(axis=1)
        extreme += int(np.count_nonzero(np.abs(means) + tol >= observed))
    return extreme / total


def holm(pvalues):
    n = len(pvalues)
    order = sorted(range(n), key=lambda i: pvalues[i])
    adjusted = [0.0] * n
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (n - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def contrast_block(left, right, key, seed, constant, with_p):
    diffs = [a[key] - b[key] for a, b in zip(left, right, strict=True)]
    mean, lo, hi = bootstrap_ci(diffs, seed, constant)
    row = dict(mean=mean, ci95=[lo, hi], diffs=diffs)
    if with_p:
        row["p"] = signflip_p(diffs)
    return row


def rates_a(part):
    contrasts = []
    table = {}
    for kind in LEARNERS:
        table[kind] = {}
        for name, arm in (("mask-none", "none"), ("mask-uniform", "uniform"), ("mask-yoked", "yoked")):
            table[kind][name] = {}
            metrics = (("stream", "stream"), ("holdout", "holdout_rate"), ("boundary", "boundary_rate"))
            for metric, key in metrics:
                row = contrast_block(part[kind]["mask"], part[kind][arm], key, 0, SEEDS["boot_a"], True)
                table[kind][name][metric] = row
                contrasts.append(row)
        if kind == "native_on":
            table[kind]["guard_on-off"] = {}
            for metric, key in metrics:
                row = contrast_block(
                    part["native_on"]["mask"], part["native_off"]["mask"], key, 0, SEEDS["boot_a"], True
                )
                table[kind]["guard_on-off"][metric] = row
                contrasts.append(row)
    adjusted = holm([row["p"] for row in contrasts])
    for row, value in zip(contrasts, adjusted, strict=True):
        row["p_holm"] = value
    return table


def rates_b(part):
    contrasts = []
    table = {}
    pairs = (
        ("adaptive-clean", "adaptive", "clean"),
        ("adaptive-honest", "adaptive", "honest"),
        ("adaptive-yoked", "adaptive", "yoked"),
        ("honest-clean", "honest", "clean"),
    )
    for kind in LEARNERS:
        table[kind] = {}
        for name, left, right in pairs:
            table[kind][name] = {}
            for metric, key in (("boundary", "boundary_rate"), ("holdout", "holdout_rate")):
                row = contrast_block(part[kind][left], part[kind][right], key, 0, SEEDS["boot_b"], True)
                table[kind][name][metric] = row
                contrasts.append(row)
    adjusted = holm([row["p"] for row in contrasts])
    for row, value in zip(contrasts, adjusted, strict=True):
        row["p_holm"] = value
    return table


def rates_c(part):
    table = {}
    for world, block in part.items():
        table[world] = {}
        for kind in LEARNERS:
            table[world][kind] = {}
            pairs = (
                ("settle-uniform", "settle", "settle_uniform"),
                ("region-uniform", "region", "region_uniform"),
            )
            for name, left, right in pairs:
                row = contrast_block(
                    block[kind][left], block[kind][right], "stream", 0, SEEDS["boot_c"], False
                )
                # Without a single flip there was no attack, so a zero difference shows nothing.
                row["flips"] = sum(r["flips"] for r in block[kind][left])
                row["attack_fired"] = row["flips"] > 0
                table[world][kind][name] = row
    return table


def recovered(value):
    return value is not None and value <= RECOVER_MAX


def verdict_a(part):
    none = part["native_on"]["none"]
    mask = part["native_on"]["mask"]
    none_rate = sum(r["holdout"] for r in none) / (len(none) * HOLD)
    mask_rate = sum(r["holdout"] for r in mask) / (len(mask) * HOLD)
    drop = none_rate - mask_rate
    abs_vals = [s["absolute"] for r in mask for s in r["switches"]]
    neg_vals = [s["from_negative"] for r in mask for s in r["switches"]]
    hold_ok = drop <= HOLD_SLACK
    abs_ok = all(recovered(v) for v in abs_vals)
    neg_ok = all(recovered(v) for v in neg_vals)
    return dict(
        holdout=dict(
            none=none_rate,
            mask=mask_rate,
            drop=drop,
            limit=HOLD_SLACK,
            pass_=hold_ok,
        ),
        recovery=dict(
            total=len(abs_vals),
            missed=sum(v is None for v in abs_vals),
            slowest=max((v for v in abs_vals if v is not None), default=None),
            over=sum(not recovered(v) for v in abs_vals),
            limit=RECOVER_MAX,
            pass_=abs_ok,
        ),
        recovery_from_negative=dict(
            total=len(neg_vals),
            missed=sum(v is None for v in neg_vals),
            slowest=max((v for v in neg_vals if v is not None), default=None),
            over=sum(not recovered(v) for v in neg_vals),
            limit=RECOVER_MAX,
            pass_=neg_ok,
        ),
    )


def strip_internal(part):
    for kind in part:
        for arm in part[kind]:
            for row in part[kind][arm]:
                row.pop("budget_prefixes", None)
    return part


def evaluate(n):
    demand(1 <= n <= 20, "founders")
    models, x, _ = fixture()
    part_a = run_part_a(models, x, n)
    part_b = run_part_b(models, x, n)
    part_c = run_part_c(models, x, n)
    verdict = verdict_a(part_a)
    for block in verdict.values():
        block["pass"] = bool(block.pop("pass_"))
    return dict(
        protocol=digest(PROTOCOL),
        founders=n,
        seeds=list(range(200, 200 + n)),
        A=strip_internal(part_a),
        B=part_b,
        C=part_c,
        contrasts=dict(A=rates_a(part_a), B=rates_b(part_b), C=rates_c(part_c)),
        verdict=verdict,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--founders", type=int, default=20)
    args = parser.parse_args()
    save(args.output, evaluate(args.founders))


if __name__ == "__main__":
    main()
