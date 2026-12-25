"""Verify all paired inputs, orientation evidence, outcomes and denominators from three raw archives."""

import argparse
import json
from collections import Counter
from pathlib import Path

import har_eval
import numpy as np
import pocket_eval
import validity_inputs as inputs
from check_handset import SOURCE, parse
from check_reference import history_neighbors, replay
from check_return import WORLDS, independent, matched, totals
from check_scope import grade
from check_validity import PEOPLE, ROOT, SWAPPED, require, sha

from tfcd.artifacts import fixture

LOCK = "ee604d07f5d3e4c1b688866205b725d45b05245798f5b50ba5833329124194c9"
FIELDS = ("votes", "state", "use", "pick", "mixed_prior", "same_only", "direct")
STATES = ("missing", "mixed", "same", "opposite")


def draws(data, person, rep, y, *, seed=25122540):
    def gen(j):
        return np.random.default_rng([seed, data, person, rep, j])

    n = 144 if data in (1, 2) else 88
    rng = gen(0)
    pools = [np.where(y == j)[0] for j in range(2)]
    batch = []
    for ids in pools:
        batch.extend(rng.choice(ids, n // 2, replace=False).tolist())
    rng.shuffle(batch)
    t = gen(1)
    a, b = (
        [int(t.integers(32, 56)), int(t.integers(88, 113))]
        if n == 144
        else [int(t.integers(21, 35)), int(t.integers(53, 71))]
    )
    errors = gen(2).uniform(size=n) < 0.1
    yield "survey", batch, a, b, errors
    if data == 5:
        later = gen(3)
        tail = sorted(i for ids in pools for i in later.choice(ids[32:], size=36, replace=False).tolist())
        early = [int(ids[i]) for i in range(8) for ids in pools]
        whole = [int(ids[i]) for i in range(3, 32, 4) for ids in pools]
        cold = sorted(int(j) for ids in pools for j in ids[:32])[:16]
        for key, h in (("first", early), ("spread", whole), ("single", cold)):
            yield key, h + tail, a, b, errors


def neighbors(x, warm):
    size = np.linalg.norm(x, axis=1)
    return [
        sorted(range(warm), key=lambda j, i=i: -np.dot(x[i], x[j]) / (size[i] * size[j]))[:5]
        for i in range(warm, len(x))
    ]


def audit(r, closest, cell):
    q = r["route"]
    w, z = r["warm"], r["reported"]
    require(
        set(q) == set(FIELDS)
        and all(len(xs) == len(z) and all(type(t) is int for t in xs) for xs in q.values()),
        "invalid route",
    )
    tally = cell.setdefault("counts", Counter())
    tally["streams"] += 1
    head = z[:w]
    can_test = 5 <= sum(head) <= w - 5
    failures = []
    first = r["changes"][0] if r["changes"] else w
    for i, y in enumerate(r["truth"]):
        old = r["scoped"]["action"][i]
        h, c = r["local"][i], r["candidate"][i]
        count = sum(head[j] for j in closest[i - w]) if i >= w else 0
        state = 0
        if i >= w and can_test and count in (0, 5) and not r["forced"][i]:
            last = failures[-3:]
            state = 2 if last == [False] * 3 else 3 if last == [True] * 3 else 1
        alternative = old if i >= w and not r["forced"][i] else h
        direct = choice = h
        if state in (2, 3):
            direct = int((count == 5) == (state == 2))
            choice = alternative = c if c == direct else h
        positive = choice if state == 2 else h
        require(
            (count, state, int(choice != h), choice, alternative, positive, direct)
            == tuple(q[k][i] for k in FIELDS),
            f"route at {i}",
        )
        if i < w:
            continue
        failures.append((count >= 3) != z[i])
        scores = dict(
            n=1,
            local=h == y,
            candidate=c == y,
            knn48=r["knn48"][i] == y,
            native=r["native"][i] == y,
            pick=choice == y,
            prior=old == y,
            direct=direct == y,
            mixed_prior=alternative == y,
            same_only=positive == y,
            ceiling=y in (h, c),
        )
        cell.setdefault("all", Counter()).update(scores)
        if i >= first:
            cell.setdefault("people", {}).setdefault(str(r["person"]), Counter()).update(scores)
        cell.setdefault(STATES[state], Counter()).update(
            n=1,
            correct=choice == y,
            disagree=c != h,
            shared_only=c == y != h,
            local_only=h == y != c,
            both_wrong=c == h != y,
            use=h != choice,
            rescued=choice == y != old,
            lost=old == y != choice,
        )
    for state in STATES:
        cell.setdefault(state, Counter()).update(
            dict.fromkeys(
                (
                    "n",
                    "correct",
                    "disagree",
                    "shared_only",
                    "local_only",
                    "both_wrong",
                    "use",
                    "rescued",
                    "lost",
                ),
                0,
            )
        )
    if len(r["changes"]) == 2:
        a, b = r["changes"]
        s = q["state"]
        on = s[a] != 3 and 3 in s[a + 1 : a + 9]
        off = s[b] == 3 and len(set(s[b : b + 9])) > 1
        back = s[b] == 3 and 2 in s[b + 1 : b + 9]
        tally.update(on=on, off=off, restored=back, paired=on and back)


def check_summary(cells, report):
    results = {}
    for name, kinds in (
        ("fixed", ["fixed"]),
        ("return", ["reverse", "noisy"]),
        ("permanent", ["stay", "stay_noise"]),
    ):
        for control in ["local", "prior"]:
            people = sorted(cells["fixed"]["people"], key=int)
            delta = np.zeros(len(people))
            for i, p in enumerate(people):
                for world in kinds:
                    v = cells[world]["people"][p]
                    delta[i] += (v["pick"] - v[control]) / v["n"] / len(kinds)
            idx = np.random.default_rng(25122541).integers(0, len(delta), size=(10000, len(delta)))
            lo, hi = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975]).tolist()
            results[name + "/" + control] = dict(
                mean=float(delta.mean()), ci95=[lo, hi], passed=lo > (-0.02 if name == "fixed" else 0)
            )
    event = cells["reverse"]["counts"]
    n = event["streams"]
    fixed = cells["fixed"]
    alarms = {key: event[key] / n for key in ("on", "off", "restored")}
    alarms["false"] = fixed["opposite"]["n"] / fixed["all"]["n"]
    good = (
        event["on"] * 10 >= 9 * n
        and event["off"] * 10 >= 9 * n
        and 50 * fixed["opposite"]["n"] <= fixed["all"]["n"]
    )
    good = good and all(v["passed"] for v in results.values())
    require(report == dict(tests=results, alerts=alarms, passed=good), "statistical screen")
    return good


def verify(har, motion, phone, folder):
    ledger = folder / "events.jsonl"
    result = json.loads((folder / "witness-route.json").read_bytes())
    require(
        result["protocol"] == LOCK == sha(ROOT / "research/WITNESS_ROUTE_PROTOCOL.md")
        and sha(har) == har_eval.SHA == result["har"]
        and sha(motion) == pocket_eval.SHA == result["motion"]
        and sha(phone) == result["phone"] == SOURCE
        and sha(ledger) == result["trace"],
        "fingerprints",
    )
    models, _, _ = fixture()
    groups = {}
    n = ticks = 0
    with ledger.open() as f:
        for data in range(1, 6):
            w = 24 if data < 3 else 16
            if data == 5:
                source, _ = parse(phone)
                names = range(1630, 1651)
            else:
                kind = "motion" if data < 3 else "har"
                swapped = data % 2 == 0
                source = inputs.banks(har, motion, swapped)[kind]
                names = (SWAPPED if swapped else PEOPLE)[kind]
            for i, p in enumerate(names):
                x, y, pred = source[p]
                for rep in range(16):
                    for arm, ids, a, b, bad in draws(data, p, rep, y):
                        require(len(ids) == len(set(ids)) == len(bad), "repeated window")
                        rows = {k: json.loads(next(f)) for k in WORLDS}
                        points = x[ids]
                        features = inputs.geometry(points, w)
                        closest = neighbors(points, w)
                        nearest = history_neighbors(points, w)
                        for k, truth, observed, cuts in independent(a, b, y[ids], bad, features[-1]):
                            r = rows[k]
                            keys = (
                                "data",
                                "arm",
                                "person",
                                "repeat",
                                "warm",
                                "world",
                                "cuts",
                                "changes",
                                "pick",
                                "vote",
                                "truth",
                                "reported",
                            )
                            require(
                                tuple(r[key] for key in keys)
                                == (
                                    data,
                                    arm,
                                    p,
                                    rep,
                                    w,
                                    k,
                                    [a, b],
                                    cuts,
                                    ids,
                                    pred[ids].tolist(),
                                    truth,
                                    observed,
                                )
                                and len(truth) == len(r["native"]) == len(r["strict"]),
                                "source series",
                            )
                            inputs.verify_votes(r, features)
                            replay(r, nearest, {})
                            grade(r, {}, rows["fixed"])
                            totals(r, models[i % 20], points, {})
                            cell = groups.setdefault(f"{data}/{arm}", {}).setdefault(k, {})
                            audit(r, closest, cell)
                            n += 1
                            ticks += len(truth)
                        for k, v in (
                            ("reverse", "stay"),
                            ("partial", "stay_partial"),
                            ("noisy", "stay_noise"),
                            ("fixed", "masked"),
                        ):
                            end = len(ids) if k == "fixed" else b + 1
                            matched(rows[k], rows[v], end)
                            for key in FIELDS:
                                require(
                                    rows[k]["route"][key][:end] == rows[v]["route"][key][:end],
                                    "visible future",
                                )
                print("Reconstructed", data, p, n, flush=True)
        require(
            not f.read() and n == 17664 == result["streams"] and ticks == 1726464 == result["ticks"],
            "coverage",
        )
    require(groups == result["groups"] and groups.keys() == result["checks"].keys(), "outcomes")
    checks = {k: check_summary(v, result["checks"][k]) for k, v in groups.items()}
    require(result["passed"] == all(checks[f"{k}/survey"] for k in range(1, 6)), "overall decision")
    print("All input sequences and response histories match", checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("har", "motion", "phone", "folder"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    verify(args.har, args.motion, args.phone, args.folder)
