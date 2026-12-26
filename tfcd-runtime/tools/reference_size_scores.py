"""Keep selection and credit fixed while changing the origin of the first linear reference."""

import argparse
import hashlib
import json
from collections import Counter, deque
from pathlib import Path

import hard_eval as hard
import numpy as np
from anchor_return_scores import monitor
from check_context_lock import votes
from cohort_alarm_scores import GROUPS, WORLDS, draw, population, switch
from fault_eval import demand, save
from live_context_eval import ROOT
from recent_scope_scores import TEST as SEEN
from recent_scope_scores import direction, evaluate
from route_balance_scores import FIELDS, grade

from tfcd.artifacts import digest

PLAN = "65673db4013cf1fcf8615dacecb18b2f34ad7a018d0e31cd4848ac10c1bf5d7d"
PARENT = "e50d7e8621b3e183048302a0d02ff0529de2a71b8496a5d19677c03a732b3321"
TEST = (2027010401, 2027010501, 2027010601)
NAMES = ("pair", "other48", "other24", "local", "average", "other96", "other384", "pair96")
DETAIL = ("all_in", "armed_in", "offered", "first_win", "first_loss", "late_lock", "missed", "avoided")
BASIC = ("armed", "alarms", "announced", "multiple")


def references(sender, receiver):
    sx, sy = sender[:2]
    x, y = receiver[:2]
    bias = np.column_stack([x[24:], np.ones(len(x) - 24)])
    scores = {}
    for key, n, k in (
        ("pair", 24, 24),
        ("other48", 48, 0),
        ("other24", 24, 0),
        ("local", 0, 24),
        ("other96", 96, 0),
        ("other384", 384, 0),
        ("pair96", 96, 24),
    ):
        train = np.vstack((sx[:n], x[:k]))
        labels = np.r_[sy[:n], y[:k]]
        scores[key] = bias @ hard.ridge_fit(train, labels)
    scores["average"] = (scores["other24"] + scores["local"]) / 2
    return {key: (value >= 0.5).astype(int).tolist() for key, value in scores.items()}


def cut(x, h, p, y, ticks):
    """The caller supplies only alarms from the delayed receipt monitor."""
    answers = []
    recent = deque(maxlen=24)
    own = Counter()
    start = 0
    for j, v in enumerate(x):
        if j:
            e = 1 if x[j - 1] != y[j - 1] else -1
            recent.append(e)
            own[p[j - 1]] += e
            if j - 65 >= start:
                old = j - 65
                own[p[old]] -= 1 if x[old] != y[old] else -1
        if j + 24 in ticks:
            own.clear()
            start = j
        if j >= 36:
            sign = direction(own[p[j]], sum(recent))
            answers.append(h[j] if sign == 0 else v ^ int(sign > 0))
    return answers


def decompose(a, h, y, who, plan, take, on):
    direct = proposals = missed = avoided = net = 0
    first = {}
    total = Counter()
    for guess, home, truth, key, offer, paid in zip(a, h, y, who, plan, take, strict=True):
        direct += int(guess == truth) - int(home == truth)
        if on and offer != home:
            diff = 1 if offer == truth else -1
            proposals += diff
            if paid:
                first.setdefault(key, diff)
                total[key] += diff
                net += diff
            else:
                demand(total[key] == -1, "missed credit")
                missed += int(diff > 0)
                avoided += int(diff < 0)
        else:
            demand(not paid, "unavailable")
    demand(proposals - missed + avoided == net, "debit")
    late = sum(total[k] < 0 and win == 1 for k, win in first.items())
    return [
        direct,
        direct * int(on),
        proposals,
        sum(v > 0 for v in first.values()),
        sum(v < 0 for v in first.values()),
        late,
        missed,
        avoided,
    ]


def evaluate_source(a, h, people, y, member, flip, cuts, fixed, mark):
    ready, _, ticks, _ = monitor(a, y[24:], 8)
    offer = cut(a, h[24:], people[24:], y[24:], ticks)
    take = evaluate(offer, h[60:], y[60:], people[60:], ready)
    for trace in (a, offer, take):
        mark.update(bytes(trace))
    values = grade(take, a[36:], h[60:], people[60:], y[60:], member[60:], flip, cuts)
    extra = [int(ready), len(ticks), int(bool(ticks)), int(len(ticks) > 1)]
    if fixed:
        extra.extend(decompose(a[36:], h[60:], y[60:], people[60:], offer, take, ready))
    return values, extra


def panel(group, world):
    fixed = world == "fixed"
    mark = hashlib.sha256()
    right = knn = 0
    rows = {key: [] for key in NAMES}
    details = {key: [] for key in NAMES}
    for (x, base, ids, order), cuts, answers in group:
        y, member, state = switch(ids, order, cuts, base, world)
        (near, _), (home, _) = votes(x, np.array(y), x[:0], lengths=(48,))
        h = list(map(int, home))
        k = list(map(int, near))
        right += sum(h[t] == y[t] for t in range(60, len(x)))
        knn += sum(k[t] == y[t] for t in range(60, len(x)))
        flip = [int(a and b) for a, b in zip(member[60:], state[60:], strict=True)]
        for data in (ids, y, h, k, flip):
            mark.update(bytes(data))
        for key in NAMES:
            values, extra = evaluate_source(answers[key], h, ids, y, member, flip, cuts, fixed, mark)
            rows[key].append(values)
            details[key].append(extra)
    methods = {}
    counts = {}
    for key in NAMES:
        data = {
            k: (max if k in ("floor", "episode") else sum)(seq)
            for k, seq in zip(FIELDS, zip(*rows[key], strict=True), strict=True)
        }
        ok = right + data["net"] >= max(right, knn)
        success = (
            ok
            and data["loans"] > 0
            and data["floor"] <= 1
            and all(data[k] >= 0 for k in ("change", "stable", "later", "flipped"))
        )
        methods[key] = dict(**data, scores_ok=ok, passed=success)
        counts[key] = dict(
            zip(BASIC + (DETAIL if fixed else ()), map(sum, zip(*details[key], strict=True)), strict=True)
        )
    return dict(
        home=right, knn=knn, trace=mark.hexdigest(), methods=methods, account=counts, primary=rows["pair"]
    )


def score(har):
    p = ROOT / "research/evidence/recent-scope.json"
    demand(digest(p) == PARENT and digest(ROOT / "research/REFERENCE_SIZE_PROTOCOL.md") == PLAN, "source")
    ref = json.loads(p.read_bytes())
    demand(digest(har) == ref["har"], "har")
    groups = population(har)
    cells = {}
    for s in (*SEEN, *TEST):
        streams = [draw(groups, s + j) for j in range(20)]
        for index, side in enumerate(GROUPS):
            packets = [(v[index], cuts, references(v[1 - index], v[index])) for v, cuts in streams]
            for w in WORLDS:
                key = f"{s}/{side}/{w}"
                cell = panel(packets, w)
                if s in SEEN:
                    orig = ref["cells"][key]
                    demand(
                        cell["home"] == orig["home"]
                        and cell["knn"] == orig["knn"]
                        and cell["methods"]["other24"] == orig["methods"]["cut"]
                        and cell["account"]["other24"]["armed"] == orig["armed"],
                        "preserved",
                    )
                cells[key] = cell
                print(key, [name for name, out in cell["methods"].items() if out["passed"]], flush=True)
    return dict(
        schema="tfcd.reference-size.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        fields=list(FIELDS),
        test=list(TEST),
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.har))
