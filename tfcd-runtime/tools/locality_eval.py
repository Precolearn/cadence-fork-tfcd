"""Compare global and regional explanations of frozen personal prediction errors. Offline only."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import projected_route
from fault_eval import demand, save
from handset_eval import participants
from return_eval import PAIRS, observe, prefix, worlds
from validity_eval import ROOT, har_bank, motion_bank
from witness_route_eval import MISSING, MIXED, OPPOSITE, SAME, panels, route

from tfcd.artifacts import digest, fixture

PLAN = "1370611fea322624b55dfa71b779218d7d6a24d35538f007dbb0d0c40b2286bd"
PROTOCOL = ROOT / "research/LOCALITY_PROTOCOL.md"
SEED = 25122560
FIELDS = ("state", "pick", "all_flip", "global_only", "capital", "unresolved")
CASES = {
    "fixed": ("fixed",),
    "return": ("reverse", "noisy"),
    "permanent": ("stay", "stay_noise"),
    "half": ("stay_partial",),
    "oblique": ("stay_oblique",),
}


def state_at(q, eligible):
    if not eligible:
        return MISSING
    if q >= 0.7:
        return OPPOSITE
    if q <= 0.3:
        return SAME
    return MIXED


def pick(s, c, h, p):
    return c if s in (SAME, OPPOSITE) and c == (p ^ (s == OPPOSITE)) else h


def decide(x, w, votes, reported, shared, local, forced):
    """Predict, then settle. No world, cut, time of return or truth is an input."""
    demand(5 <= w < len(x) and x.shape == (len(reported), 4) and np.isfinite(x).all(), "inputs")
    head = reported[:w]
    demand(all(z in (0, 1) for z in head), "warm-up")
    covered = 5 <= sum(head) <= w - 5
    prior = np.array([0.5, 0.25] + [1 / 32] * 8)
    simple = np.array([0.67, 0.33])
    weights = prior.copy()
    two = simple.copy()
    funds = [1.0, 1.0]
    median = np.median(x[:w], axis=0)
    above = x >= median
    flips = np.column_stack([np.zeros(len(x), bool), np.ones(len(x), bool), above, ~above])
    paths = {k: [] for k in FIELDS}
    for t, (pattern, n, z, c, h, block) in enumerate(
        zip(flips, votes, reported, shared, local, forced, strict=True)
    ):
        demand(
            0 <= n <= 5 and z in (None, 0, 1) and c in (0, 1) and h in (0, 1) and block in (0, 1), "trace"
        )
        p = int(n >= 3)
        minority = min(n, 5 - n)
        eligible = t >= w and covered and minority <= 1 and not block
        state = state_at(float(weights @ pattern), eligible)
        marginal = state_at(two[1], eligible)
        global_flag = int(t >= w and covered and not block and weights[1] >= 0.7)
        left, right = (v >= 100 for v in funds)
        capital = c if t >= w and not block and left and not right else h
        values = (
            state,
            pick(state, c, h, p),
            global_flag,
            pick(marginal, c, h, p),
            capital,
            int(left == right),
        )
        for key, value in zip(FIELDS, values, strict=True):
            paths[key].append(value)
        if t < w:
            continue
        if block or z is None:
            weights = prior.copy()
            two = simple.copy()
            continue
        if c != h:
            funds[0] *= 1.5 if c == z else 0.5
            funds[1] *= 1.5 if h == z else 0.5
        error = (0.06, 0.18, 0.30)[minority]
        likelihood = np.where(pattern == (p != z), 1 - error, error)
        weights *= likelihood
        two *= likelihood[:2]
        weights = 0.97 * weights / weights.sum() + 0.03 * prior
        two = 0.97 * two / two.sum() + 0.03 * simple
    return paths


def contexts(points, y, w, a, b, noise, data, person, rep, *, projection=False):
    yield from worlds(points, y, w, a, b, noise)
    seed = projected_route.SEED if projection else SEED
    sd = points[:w].std(axis=0)
    standard = (points - points[:w].mean(axis=0)) / np.where(sd > 0, sd, 1)
    for mode in range(4, 6 if projection else 5):
        direction = np.random.default_rng([seed, data, person, rep, mode]).standard_normal(4)
        height = standard @ direction
        label = "oblique"
        if mode == 5:
            height = np.abs(height - np.median(height[:w]))
            label = "band"
        side = height >= np.median(height[:w])
        for name, end in ((label, b), ("stay_" + label, len(points))):
            target = y.copy()
            target[a:end] ^= side[a:end]
            yield name, target, target, [a, b] if name == label else [a]


def experiment(data, bank, models, *, projection=False):
    seed = projected_route.SEED if projection else SEED
    x, y, person, weights = bank
    w = 24 if data < 3 else 16
    for j, user in enumerate(sorted(set(person.tolist()))):
        xx, yy = x[person == user], y[person == user]
        for rep in range(16):
            for arm, ids, a, b, noise in panels(data, xx, yy, user, rep, seed=seed):
                if arm not in ("survey", "single"):
                    continue
                points = xx[ids]
                logged = {}
                for kind, target, z, changes in contexts(
                    points, yy[ids], w, a, b, noise, data, user, rep, projection=projection
                ):
                    if arm == "single" and kind != "fixed":
                        break
                    d = observe(models[j % 20], points, z, weights, w)
                    q = d["route"] = route(points, z, w, d)
                    d["region"] = decide(
                        points, w, q["votes"], z.tolist(), d["candidate"], d["local"], d["forced"]
                    )
                    if projection:
                        d["projection"] = projected_route.decide(points, w, z.tolist(), d)
                    if kind in PAIRS or kind in ("stay_oblique", "stay_band"):
                        prefix(logged[PAIRS.get(kind, kind.removeprefix("stay_"))], d, b + 1)
                    if kind == "masked":
                        prefix(logged["fixed"], d, len(z))
                    if arm == "single":
                        demand(not any(d["region"]["state"]), "unsupported")
                    logged[kind] = d
                    yield dict(
                        data=data,
                        arm=arm,
                        person=user,
                        repeat=rep,
                        warm=w,
                        pick=ids.tolist(),
                        cuts=[a, b],
                        changes=changes,
                        world=kind,
                        truth=target.tolist(),
                        reported=z.tolist(),
                        **d,
                    )


def score(r, cell):
    w = r["warm"]
    start = r["changes"][0] if r["changes"] else w
    a, b = r["cuts"]
    region = r["region"]
    state = np.array(region["state"])
    y = np.array(r["truth"])
    c, h = np.array(r["candidate"]), np.array(r["local"])
    pred = {k: np.array(region[k]) for k in ("pick", "global_only", "capital")}
    pred.update(
        local=h,
        candidate=c,
        prior=np.array(r["scoped"]["action"]),
        three=np.array(r["route"]["pick"]),
        native=np.array(r["native"]),
        knn48=np.array(r["knn48"]),
    )

    def totals(lo):
        return dict(n=len(y) - lo, **{k: int((v[lo:] == y[lo:]).sum()) for k, v in pred.items()})

    cell.setdefault("all", Counter()).update(totals(w))
    cell.setdefault("people", {}).setdefault(str(r["person"]), Counter()).update(totals(start))
    tick = np.arange(len(y))
    valid = tick >= w
    use = pred["pick"] != h
    inc = state == OPPOSITE
    agree = (np.array(r["route"]["state"]) == SAME) & (np.array(r["route"]["pick"]) != h)
    flags = cell.setdefault("events", Counter())
    flags.update(
        streams=1,
        uses=int((use & valid).sum()),
        wins=int((use & valid & (c == y)).sum()),
        both=int(((c != y) & (h != y) & valid).sum()),
        no_basis=int(((state == MISSING) & valid).sum()),
        mixed=int((state == MIXED).sum()),
        opposite=int(inc.sum()),
        capital_unknown=sum(region["unresolved"][w : w + 32]),
        old_subset=int(agree.sum()),
        old_correct=int((agree & (c == y)).sum()),
        here_correct=int((agree & (pred["pick"] == y)).sum()),
    )
    if len(r["changes"]) == 2:
        flags.update(
            on=int(not inc[a] and inc[a + 1 : a + 9].any()),
            back=int(inc[b] and (state[b + 1 : b + 9] == SAME).any()),
        )
    if "partial" in r["world"] or "oblique" in r["world"]:
        last = b if len(r["changes"]) == 2 else len(y)
        flags.update(exposed=last - a, as_global=sum(region["all_flip"][a:last]))


def summarize(group, *, projection=False):
    tests = {}
    cases = {**CASES, "band": ("stay_band",)} if projection else CASES
    control = "axes" if projection else "global_only"
    seed = projected_route.SEED if projection else SEED
    for label, kinds in cases.items():
        for key in ("local", "prior", control):
            if key == control and label != "oblique":
                continue
            parts = []
            for k in kinds:
                people = group[k]["people"]
                parts.append(
                    [
                        (v["pick"] - v[key]) / v["n"]
                        for _, v in sorted(people.items(), key=lambda item: int(item[0]))
                    ]
                )
            delta = np.mean(parts, axis=0)
            draws = np.random.default_rng(seed + 1).choice(delta, (10000, len(delta)))
            ci = np.percentile(draws.mean(axis=1), [2.5, 97.5]).tolist()
            tests[label + "/" + key] = dict(
                mean=float(delta.mean()), ci95=ci, passed=ci[0] > (-0.02 if label == "fixed" else 0)
            )
    fixed = group["fixed"]
    change = group["reverse"]["events"]
    flags = dict(
        false=fixed["events"]["warning" if projection else "opposite"] / fixed["all"]["n"],
        detect=change["on"] / change["streams"],
        restore=change["back"] / change["streams"],
    )
    ok = (
        all(t["passed"] for t in tests.values())
        and flags["false"] <= 0.02
        and min(flags["detect"], flags["restore"]) >= 0.9
    )
    return dict(tests=tests, alerts=flags, passed=ok)


def evaluate(har, motion, phone, out, *, projection=False):
    plan = projected_route.PLAN if projection else PLAN
    name = "projection" if projection else "locality"
    protocol = ROOT / "research/PROJECTION_PROTOCOL.md" if projection else PROTOCOL
    expected = (14736, 1554816) if projection else (12336, 1300608)
    tally = projected_route.score if projection else score
    demand(digest(protocol) == plan, name + " protocol")
    out.mkdir(parents=True, exist_ok=False)
    models = fixture()[0]
    groups = {}
    n = ticks = 0
    path = out / "events.jsonl.gz"
    with (
        path.open("xb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=3) as f,
    ):
        for data in range(1, 6):
            if data <= 2:
                bank = motion_bank(motion, swapped=data == 2)
            elif data <= 4:
                bank = har_bank(har, swapped=data == 4)[0]
            else:
                bank = participants(phone)[:4]
            for r in experiment(data, bank, models, projection=projection):
                cell = groups.setdefault(f"{data}/{r['arm']}", {}).setdefault(r["world"], {})
                tally(r, cell)
                n += 1
                ticks += len(r["truth"])
                f.write((json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii"))
                if n % 512 == 0:
                    print(data, n, ticks, flush=True)
            print("Completed", data, n, ticks, flush=True)
    checks = {k: summarize(v, projection=projection) for k, v in groups.items() if k.endswith("/survey")}
    demand(digest(protocol) == plan and (n, ticks) == expected and len(checks) == 5, "coverage")
    passed = all(v["passed"] for v in checks.values())
    save(
        out / (name + ".json"),
        dict(
            protocol=plan,
            trace=digest(path),
            har=digest(har),
            motion=digest(motion),
            phone=digest(phone),
            streams=n,
            ticks=ticks,
            groups=groups,
            checks=checks,
            passed=passed,
        ),
    )
    print(f"All {name} criteria met", passed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("har", "motion", "phone", "folder"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--projection", action="store_true")
    args = cli.parse_args()
    evaluate(args.har, args.motion, args.phone, args.folder, projection=args.projection)
