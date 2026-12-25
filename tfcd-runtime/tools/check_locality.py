"""Check regional decisions, raw sources, counterfactual prefixes and paired screens."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import check_projected_route
import har_eval
import numpy as np
import pocket_eval
import validity_inputs as inputs
from check_handset import SOURCE, parse
from check_reference import history_neighbors, replay
from check_return import independent, matched, totals
from check_scope import grade
from check_validity import PEOPLE, ROOT, SWAPPED, require, sha
from check_witness_route import audit, draws, neighbors

from tfcd.artifacts import fixture

LOCK = "1370611fea322624b55dfa71b779218d7d6a24d35538f007dbb0d0c40b2286bd"
COLUMNS = ("state", "pick", "all_flip", "global_only", "capital", "unresolved")


def contexts(a, b, y, noise, points, w, mask, seed, *, projection=False):
    yield from independent(a, b, y, noise, mask)
    labels = ["oblique", "band"] if projection else ["oblique"]
    for j, label in enumerate(labels, 4):
        coeff = np.random.default_rng([*seed, j]).normal(size=4)
        projected = np.zeros(len(y))
        for axis in range(4):
            col = points[:, axis]
            center = col[:w].mean()
            scale = float(np.sqrt(np.mean((col[:w] - center) ** 2))) or 1.0
            projected += coeff[axis] * (col - center) / scale
        if label == "band":
            projected = np.abs(projected - np.median(projected[:w]))
        boundary = np.median(projected[:w])
        for name, end in ((label, b), ("stay_" + label, len(y))):
            truth = [int(v) ^ int(a <= t < end and projected[t] >= boundary) for t, v in enumerate(y)]
            yield name, truth, truth, [a, b] if end == b else [a]


def recalibrate(mass, base, expectations, correct, penalty):
    next_mass = [
        m * (100 - penalty if ok == correct else penalty)
        for m, ok in zip(mass, expectations, strict=True)
    ]
    scale = sum(next_mass)
    return [(0.97 * v / scale + 0.03 * prior) for v, prior in zip(next_mass, base, strict=True)]


def assess(row, points, cell):
    q = row["region"]
    w = row["warm"]
    z = row["reported"]
    require(
        set(q) == set(COLUMNS)
        and all(len(a) == len(z) and all(type(x) is int for x in a) for a in q.values()),
        "encodings",
    )
    first = row["changes"][0] if row["changes"] else w
    a, b = row["cuts"]
    cut = [np.median(column[:w]) for column in points.T]
    ref = [0.5, 0.25] + [0.03125] * 8
    binary = [0.67, 0.33]
    scores = ref.copy()
    single = binary.copy()
    wins = losses = 0
    supported = min(z[:w].count(0), z[:w].count(1)) >= 5
    events = cell.setdefault("events", Counter())
    events["streams"] += 1
    for t, y in enumerate(row["truth"]):
        h, c = row["local"][t], row["candidate"][t]
        forced = bool(row["forced"][t])
        votes = row["route"]["votes"][t]
        p = int(votes > 2)
        mask = [v >= m for v, m in zip(points[t], cut, strict=True)]
        changes = [False, True, *mask, *(not v for v in mask)]
        qflip = sum(weight for weight, flip in zip(scores, changes, strict=True) if flip)
        available = t >= w and not forced and supported
        state = 0
        new = label = h
        if available and votes not in (2, 3):
            state = 3 if qflip >= 0.7 else 2 if qflip <= 0.3 else 1
            if state != 1 and (c != p) == (state == 3):
                new = c
            if single[int(c != p)] >= 0.7:
                label = c
        high = int(available and scores[1] >= 0.7)
        threshold = 100 * 2 ** (wins + losses)
        up, down = 3**wins >= threshold, 3**losses >= threshold
        capital = c if t >= w and not forced and up and not down else h
        require(
            tuple(q[k][t] for k in COLUMNS) == (state, new, high, label, capital, int(up == down)),
            f"conditional prediction at {t}",
        )
        if t < w:
            continue
        if c != h and not forced:
            wins += int(c == z[t])
            losses += int(c != z[t])
        if forced:
            scores = ref.copy()
            single = binary.copy()
        else:
            penalty = 6 + 12 * min(votes, 5 - votes)
            scores = recalibrate(scores, ref, changes, p != z[t], penalty)
            single = recalibrate(single, binary, [False, True], p != z[t], penalty)
        old = row["route"]["pick"][t]
        used_before = old != h and row["route"]["state"][t] == 2
        totals_here = dict(
            n=1,
            pick=new == y,
            local=h == y,
            candidate=c == y,
            capital=capital == y,
            global_only=label == y,
            prior=row["scoped"]["action"][t] == y,
            three=old == y,
            native=row["native"][t] == y,
            knn48=row["knn48"][t] == y,
        )
        cell.setdefault("all", Counter()).update(totals_here)
        if t >= first:
            cell.setdefault("people", {}).setdefault(str(row["person"]), Counter()).update(totals_here)
        events.update(
            uses=new != h,
            wins=new != h and c == y,
            both=h == c != y,
            no_basis=state == 0,
            mixed=state == 1,
            opposite=state == 3,
            capital_unknown=t < w + 32 and up == down,
            old_subset=used_before,
            old_correct=used_before and c == y,
            here_correct=used_before and new == y,
        )
        if (
            row["world"] in ("partial", "stay_partial", "oblique", "stay_oblique")
            and t >= a
            and (len(row["changes"]) == 1 or t < b)
        ):
            events.update(exposed=1, as_global=high)
    states = q["state"]
    if len(row["changes"]) == 2:
        events.update(
            on=states[a] != 3 and 3 in states[a + 1 : a + 9],
            back=states[b] == 3 and 2 in states[b + 1 : b + 9],
        )
    if row["arm"] == "single":
        require(not supported and not any(states), "one-class coverage")


def screen(cells, *, projection=False):
    people = sorted(cells["fixed"]["people"], key=int)
    n = len(people)
    idx = np.random.default_rng(25122584 if projection else 25122561).integers(n, size=(10000, n))
    results = {}
    cases = [
        ("fixed", ["fixed"]),
        ("permanent", ["stay", "stay_noise"]),
        ("return", ["reverse", "noisy"]),
        ("half", ["stay_partial"]),
        ("oblique", ["stay_oblique"]),
    ]
    if projection:
        cases.append(("band", ["stay_band"]))
    for name, kinds in cases:
        keys = ["local", "prior"]
        if name == "oblique":
            keys.append("axes" if projection else "global_only")
        for control in keys:
            delta = np.zeros(n)
            for i, p in enumerate(people):
                for kind in kinds:
                    v = cells[kind]["people"][p]
                    delta[i] += (v["pick"] - v[control]) / v["n"] / len(kinds)
            lo, hi = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975]).tolist()
            results[name + "/" + control] = dict(
                mean=float(delta.mean()), ci95=[lo, hi], passed=lo > (-0.02 if name == "fixed" else 0)
            )
    e = cells["reverse"]["events"]
    f = cells["fixed"]
    alarm = f["events"]["warning" if projection else "opposite"]
    flags = dict(
        false=alarm / f["all"]["n"],
        detect=e["on"] / e["streams"],
        restore=e["back"] / e["streams"],
    )
    ok = 50 * alarm <= f["all"]["n"] and min(e["on"], e["back"]) * 10 >= 9 * e["streams"]
    return dict(
        tests=results, alerts=flags, passed=ok and all(item["passed"] for item in results.values())
    )


def verify(har, motion, phone, folder, *, projection=False):
    ledger = folder / "events.jsonl.gz"
    seed = 25122583 if projection else 25122560
    plan = check_projected_route.LOCK if projection else LOCK
    name = "projection" if projection else "locality"
    result = json.loads((folder / (name + ".json")).read_bytes())
    expected_counts = (14736, 1554816) if projection else (12336, 1300608)
    require(
        result["protocol"] == plan == sha(ROOT / f"research/{name.upper()}_PROTOCOL.md")
        and sha(har) == har_eval.SHA == result["har"]
        and sha(motion) == pocket_eval.SHA == result["motion"]
        and sha(phone) == result["phone"] == SOURCE
        and sha(ledger) == result["trace"],
        "fingerprints",
    )
    models = fixture()[0]
    groups = {}
    n = ticks = 0
    with gzip.open(ledger, "rt", encoding="ascii") as f:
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
                    for arm, ids, a, b, bad in draws(data, p, rep, y, seed=seed):
                        if arm not in ("survey", "single"):
                            continue
                        require(len(ids) == len(set(ids)) == len(bad), "window overlap")
                        points = x[ids]
                        features = inputs.geometry(points, w)
                        closest = neighbors(points, w)
                        near = history_neighbors(points, w)
                        rows = {}
                        for k, truth, observed, cuts in contexts(
                            a,
                            b,
                            y[ids],
                            bad,
                            points,
                            w,
                            features[-1],
                            [seed, data, p, rep],
                            projection=projection,
                        ):
                            if arm == "single" and k != "fixed":
                                break
                            r = rows[k] = json.loads(next(f))
                            expected = dict(
                                data=data,
                                arm=arm,
                                person=p,
                                repeat=rep,
                                warm=w,
                                world=k,
                                cuts=[a, b],
                                changes=cuts,
                                pick=ids,
                                vote=pred[ids].tolist(),
                                truth=truth,
                                reported=observed,
                            )
                            require(
                                all(r[key] == v for key, v in expected.items())
                                and len(truth) == len(r["native"]) == len(r["strict"]),
                                "source reconstruction",
                            )
                            inputs.verify_votes(r, features)
                            replay(r, near, {})
                            grade(r, {}, rows["fixed"])
                            totals(r, models[i % 20], points, {})
                            audit(r, closest, {})
                            cell = groups.setdefault(f"{data}/{arm}", {}).setdefault(k, {})
                            assess(r, points, {} if projection else cell)
                            if projection:
                                check_projected_route.assess(r, points, cell)
                            n += 1
                            ticks += len(truth)
                        if arm == "single":
                            continue
                        twins = [
                            ("reverse", "stay"),
                            ("partial", "stay_partial"),
                            ("noisy", "stay_noise"),
                            ("oblique", "stay_oblique"),
                            ("fixed", "masked"),
                        ]
                        parts = ["region", "route"]
                        if projection:
                            twins.append(("band", "stay_band"))
                            parts.append("projection")
                        for key, other in twins:
                            end = len(ids) if key == "fixed" else b + 1
                            matched(rows[key], rows[other], end)
                            for part in parts:
                                for method, v in rows[key][part].items():
                                    require(v[:end] == rows[other][part][method][:end], "lookahead")
                print("Reconstructed", data, p, n, flush=True)
        require(
            not f.read() and (n, ticks) == expected_counts == (result["streams"], result["ticks"]),
            "coverage",
        )
    checks = {f"{d}/survey": screen(groups[f"{d}/survey"], projection=projection) for d in range(1, 6)}
    require(
        groups == result["groups"]
        and checks == result["checks"]
        and result["passed"] == all(v["passed"] for v in checks.values()),
        "outcomes",
    )
    print("Verified regional decisions", n, ticks, result["passed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("har", "motion", "phone", "folder"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--projection", action="store_true")
    args = cli.parse_args()
    verify(args.har, args.motion, args.phone, args.folder, projection=args.projection)
