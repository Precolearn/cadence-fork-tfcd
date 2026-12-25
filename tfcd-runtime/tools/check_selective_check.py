"""Rebuild two untouched blocks. Check table costs independently using a ternary decision tree."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import lcm
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_query_confirmation import ARMS, MODES, answer, read_ledgers
from check_query_cost import inequalities, prepare
from check_recipient import reconstruct
from check_validity import ROOT, require, sha

PROTOCOL = "55da3fb58e961da244dd312275a45d1e832536bcec39040e19b4f8cfca915162"
GAP = "36f1180d80bece71dc86949877031b691dd1d0765af0ac49a8f8fa9b934e3668"
PARENT = "679a98102a427cb2bedcdee857f0e3d361be3e92adbdba71242b8b441b09a222"


@lru_cache(maxsize=10)
def scenarios(level, correct):
    if level < 2:
        return ((bool(level), 0),)
    if level == 2:
        return ((correct, 1), (not correct, 1))
    require(level in (3, 4), "unknown treatment")
    model = "confirm" if level == 3 else "majority"
    base = answer(model, correct, 0)
    return (base, *(answer(model, correct, t) for t in range(1, base[1] + 1)))


def pieces(item):
    _, g, w, b, p, d, s = item
    yield 32 * w + g, d
    if w == 3:
        if b == 1:
            yield 128 + g, d
        yield 160 + p, d
        yield 190, d
        yield 191, s


def recount(lines, events, policy):
    require(len(policy) == 16 and all(type(v) is int and v in range(5) for v in policy), "invalid policy")
    use = [0] * 5
    fees = [0] * 5
    borrow = [0, 0]
    loads = Counter()
    extra = Counter()
    rewards = [0] * 191 + [Fraction()]
    lost = defaultdict(Counter)
    need = 0
    for entry, event in zip(lines, events, strict=True):
        j, _, w, _, _, d, _ = event
        key = policy[j]
        path = entry[1:6]
        raw = scenarios(key, d == 1)
        yes, cost = raw[0]
        use[key] += 1
        fees[key] += cost
        loads[path] += cost
        extra[path] = max(extra[path], max(n for _, n in raw) - cost)
        if w == 3:
            need += d
            if key == 1:
                borrow[int(d < 0)] += 1
        for i, amount in pieces(event):
            rewards[i] += amount * yes
            lost[i][path] = max(lost[i][path], max(amount * (yes - z) for z, _ in raw))
    risks = {}
    for scale, reduce in zip(MODES, (lambda _: 0, max, sum), strict=True):
        result = rewards.copy()
        for i, penalty in lost.items():
            result[i] -= reduce(penalty.values())
        people = result[160:190]
        cells = sum(min(result[g:128:32]) >= 0 and result[128 + g] >= 1 for g in range(32))
        passed = cells == 32 and min(people) >= 0 and result[190] >= need and result[191] > 0
        total = sum(fees) + reduce(extra.values())
        peak = max(loads[path] + (extra[path] if scale != "clean" else 0) for path in loads)
        risks[scale] = dict(
            votes=total,
            peak=peak,
            gain=result[190],
            cells=cells,
            protected=sum(x >= 0 for x in people),
            minimum=min(people),
            above=[result[-1].numerator, result[-1].denominator],
            score=passed,
            passed=passed and total <= len(lines),
        )
    return dict(events=len(lines), required=need, uses=use, charges=fees, direct=borrow, risk=risks)


def clean_plans(rules, goal, sizes):
    """Visit costly decisions first. Omit a test once even the worst suffix cannot fail it."""
    order = sorted(range(16), key=lambda i: (-sizes[i], i))
    best = [[0] * len(goal) for _ in range(17)]
    worst = [[0] * len(goal) for _ in range(17)]
    for t in range(15, -1, -1):
        for k, row in enumerate(rules):
            best[t][k] = best[t + 1][k] + max(row[order[t]])
            worst[t][k] = worst[t + 1][k] + min(row[order[t]])

    def visit(depth, code, needs):
        live = []
        for i, value in needs:
            if value > best[depth][i]:
                return
            if value > worst[depth][i]:
                live.append((i, value))
        if not live:
            remaining = order[depth:]
            for tail in product(range(3), repeat=len(remaining)):
                yield code + sum(a * 3**j for j, a in zip(remaining, tail, strict=True))
            return
        j = order[depth]
        for a in range(3):
            yield from visit(depth + 1, code + a * 3**j, [(i, b - rules[i][j][a]) for i, b in live])

    yield from visit(0, 0, enumerate(goal))


def requirements(stages):
    """For each possible lost answer mark the keys forced to use a more careful procedure."""
    scores, needs, hazards, prices, upper = [], [], [], [], []
    for _, events in stages:
        _, table, goal = inequalities(events)
        unit = lcm(*(row[-1].denominator for row in events))
        risks = [defaultdict(int) for _ in goal]
        bills = [[0] * 5 for _ in range(16)]
        extras = [[0] * 5 for _ in range(16)]
        for row in events:
            j = row[0]
            for a in range(5):
                outcomes = scenarios(a, row[5] > 0)
                yes, cost = outcomes[0]
                bills[j][a] += cost
                extras[j][a] = max(extras[j][a], max(c for _, c in outcomes) - cost)
                if a in (2, 3) and any(z != yes for z, _ in outcomes):
                    for i, v in pieces(row):
                        lost = int(abs(v) * (unit if i == 191 else 1))
                        if lost:
                            risks[i][lost, a + 1] |= 1 << j
        scores.extend(table)
        needs.extend(goal)
        hazards.extend(risks)
        prices.append(bills)
        upper.append(extras)
    return scores, needs, hazards, np.asarray(prices), np.asarray(upper)


def check_optimum(stages):
    rules, goal, dangers, prices, extra = requirements(stages)
    counts = prices[:, :, 2].sum(0).tolist()
    answers = np.fromiter(clean_plans(rules, goal, counts), dtype=np.int64)
    fast = all(
        abs(g) + sum(max(abs(int(c)) for c in r) for r in row) < 2**62
        for row, g in zip(rules, goal, strict=True)
    )
    weights = np.asarray(rules, dtype=np.int64 if fast else object)
    needs = np.asarray(goal, dtype=weights.dtype)
    caps = prices[:, :, 2].sum(1)
    strict = dict(permitted=None, restricted=None)
    diagnostic = strict.copy()
    for start in range(0, len(answers), 2048):
        codes = answers[start : start + 2048]
        states = (codes[None, :] // 3 ** np.arange(16)[:, None]) % 3
        slack = -needs[:, None] + weights[:, 0, states[0]]
        for k in range(1, 16):
            slack += weights[:, k, states[k]]
        require(np.min(slack) >= 0, "negative clean margin")
        masks = [np.zeros(len(codes), dtype=np.int64) for _ in range(2)]
        for idx, risk in enumerate(dangers):
            for (cutoff, new), flag in risk.items():
                masks[new - 3][slack[idx] < cutoff] |= flag
        table = states.copy()
        for j, curr in enumerate(states):
            for lev, flags in enumerate(masks, 3):
                table[j, (curr == 2) & ((flags & (1 << j)) > 0)] = lev
        charge = prices[:, np.arange(16)[:, None], table].sum(1)
        worst = charge + extra[:, np.arange(16)[:, None], table].max(1)
        burden = (worst - caps[:, None]).max(0)
        total = charge.sum(0)
        for kind in strict:
            valid = np.arange(len(codes)) if kind == "permitted" else np.flatnonzero((table != 1).all(0))
            if not len(valid):
                continue
            j = min(valid, key=lambda i: (burden[i], total[i], codes[i]))
            opt = [int(burden[j]), int(total[j]), int(codes[j]), table[:, j].tolist()]
            if diagnostic[kind] is None or opt < diagnostic[kind]:
                diagnostic[kind] = opt
            fits = valid[burden[valid] <= 0]
            if len(fits):
                j = min(fits, key=lambda i: (total[i], codes[i]))
                opt = [int(total[j]), int(codes[j]), table[:, j].tolist()]
                if strict[kind] is None or opt < strict[kind]:
                    strict[kind] = opt
    return dict(clean=len(answers), choices=strict), diagnostic


def inspect(stages, choices, relaxed):
    scored = {}
    for name, best in choices.items():
        scored[name] = None
        if best is None:
            continue
        result = [recount(rows, events, best[-1]) for rows, events in stages]
        fit = result[:6]
        require(all(v["risk"]["single"]["score"] for v in fit), "training")
        require(sum(v["risk"]["clean"]["votes"] for v in fit) == best[-3], "clean charge")
        delta = max(v["risk"]["single"]["votes"] - v["events"] for v in fit)
        require(delta == best[0] if relaxed else delta <= 0, "worst-case charge")
        scored[name] = result
    controls = {}
    if choices["permitted"]:
        how = choices["permitted"][-1]
        for rule in ("without", "once", "confirm"):
            policy = [
                int(v if v != 1 else 0)
                if rule == "without"
                else (v if v < 2 else 2 if rule == "once" else 3)
                for v in how
            ]
            controls[rule] = [recount(raw, ev, policy) for raw, ev in stages[6:]]
    passed = bool(
        scored["permitted"] and all(v["risk"]["single"]["passed"] for v in scored["permitted"][6:])
    )
    result = dict(outcomes=scored, controls=controls)
    result["holdout_only" if relaxed else "passed"] = passed
    return result


def bucket(blocks):
    result = defaultdict(list)
    for block, valid in zip(blocks, ((0, 1), (2,), (3,), (4,), (5,), (6, 7)), strict=True):
        require(len(block) % 19 == 0, "incomplete event")
        for start in range(0, len(block), 19):
            e = block[start : start + 19]
            stage = (e[2] - 9) // 24
            require(stage in valid and e[0] in (0, 1), "draws")
            result[e[0], stage].append(e)
    return result


def read(old, mid, recent, last, prior, har):
    ref = ROOT / "research/evidence/query-confirmation.json"
    require(
        sha(ROOT / "research/SELECTIVE_CHECK_PROTOCOL.md") == PROTOCOL
        and sha(ROOT / "research/VOTE_SHORTFALL_PROTOCOL.md") == GAP
        and sha(ref) == PARENT,
        "version",
    )
    earlier, source = read_ledgers(old, mid, recent, last)
    info = json.loads(ref.read_bytes())
    require(source == info["har"] == sha(har), "data")
    with gzip.open(prior) as f:
        block = f.read(19 * info["events"] + 1)
    require(
        len(block) == 19 * info["events"] and hashlib.sha256(block).hexdigest() == info["disputes"],
        "bad ledger",
    )
    return [*earlier, block], source


def check(old, mid, recent, last, prior, har, archive, main, shortfall):
    prior_blocks, source = read(old, mid, recent, last, prior, har)
    with TemporaryDirectory() as folder:
        raw, trace = reconstruct(Path(folder), har, range(153, 201))
    with gzip.open(archive) as f:
        require(f.read(len(raw) + 1) == raw, "dispute ledger")
    parts = bucket([*prior_blocks, raw])
    selections, emergency, layouts, extra = {}, {}, {}, {}
    for i, key in enumerate(ARMS):
        stages = [(parts[i, n], prepare(parts[i, n], draws=range(9, 201))) for n in range(8)]
        chosen, supplement = check_optimum(stages[:6])
        selections[key] = chosen
        emergency[key] = supplement
        layouts[key] = inspect(stages, chosen["choices"], False)
        extra[key] = inspect(stages, supplement, True)
        print("Tree", key, chosen["clean"], supplement, flush=True)
    disputes = hashlib.sha256(raw).hexdigest()
    original = dict(
        schema="tfcd.selective-check.v1",
        protocol=PROTOCOL,
        prior=PARENT,
        har=source,
        trace=trace,
        selection=dict(protocol=PROTOCOL, prior=PARENT, choices=selections),
        layouts=layouts,
        streams=30720,
        ticks=20889600,
        events=len(raw) // 19,
        disputes=disputes,
        passed=all(v["passed"] for v in layouts.values()),
    )
    require(original == json.loads(main.read_bytes()), "wrong primary results")
    more = dict(
        schema="tfcd.vote-shortfall.v1",
        protocol=GAP,
        prior=PARENT,
        selection=dict(protocol=GAP, prior=PARENT, choices=emergency),
        disputes=disputes,
        layouts=extra,
    )
    require(more == json.loads(shortfall.read_bytes()), "wrong diagnostic results")
    print("Verified all clean solutions, five treatments, worst bills and every reported holdout score.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("old", "mid", "recent", "last", "prior", "har", "archive", "main", "shortfall"):
        cli.add_argument(field, type=Path)
    check(**vars(cli.parse_args()))
