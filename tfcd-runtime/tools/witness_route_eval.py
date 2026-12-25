"""Offline attribution of shared vs local choices, with an explicit lack-of-evidence state."""

import argparse
import json
from collections import Counter, deque
from pathlib import Path

import hard_eval as hard
import numpy as np
from fault_eval import demand, save
from handset_eval import participants
from return_eval import PAIRS, observe, prefix, worlds
from validity_eval import ROOT, har_bank, motion_bank

from tfcd.artifacts import digest, fixture

PROTOCOL = ROOT / "research/WITNESS_ROUTE_PROTOCOL.md"
PLAN = "ee604d07f5d3e4c1b688866205b725d45b05245798f5b50ba5833329124194c9"
MISSING, MIXED, SAME, OPPOSITE = range(4)
NAMES = ("missing", "mixed", "same", "opposite")
ARMS = ("survey", "first", "spread", "single")
SEED = 25122540


def choices(votes, reported, warm, shared, local, forced, prior):
    """Use the old mapping only at actual disagreements, after three settled observations."""
    demand(warm >= 5 and len(reported) >= warm, "invalid warm-up")
    counts = Counter(reported[:warm])
    demand(counts[0] + counts[1] == warm, "invalid calibration")
    covered = min(counts[0], counts[1]) >= 5
    recent = deque(maxlen=3)
    result = {k: [] for k in ("votes", "state", "use", "pick", "mixed_prior", "same_only", "direct")}
    for i, (n, z, c, h, block, g) in enumerate(
        zip(votes, reported, shared, local, forced, prior, strict=True)
    ):
        demand(type(n) is int and 0 <= n <= 5 and z in (0, 1, None), "invalid response")
        p = int(n >= 3)
        if i < warm or block or not covered or n not in (0, 5):
            state = MISSING
        elif len(recent) < 3 or len(set(recent)) > 1:
            state = MIXED
        else:
            state = OPPOSITE if recent[-1] else SAME
        decide = state in (SAME, OPPOSITE)
        target = p ^ (state == OPPOSITE)
        use = decide and h != c and c == target
        pick = c if use else h
        alt = pick if decide or block or i < warm else g
        direct = target if decide else h
        values = (n, state, int(use), pick, alt, pick if state == SAME else h, direct)
        for column, value in zip(result.values(), values, strict=True):
            column.append(value)
        if i >= warm and not block and z is not None:
            # At a disagreement a failed binary choice identifies the other answer.
            answer = pick if pick == z else 1 - pick
            recent.append(p != answer)
        else:
            recent.clear()
    return result


def route(x, z, warm, d):
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    order = np.argsort(-(unit[warm:] @ unit[:warm].T), axis=1, kind="stable")
    votes = [0] * warm + z[order[:, :5]].sum(axis=1).tolist()
    return choices(
        votes, z.tolist(), warm, d["candidate"], d["local"], d["forced"], d["scoped"]["action"]
    )


def panels(data, x, y, p, rep, *, seed=SEED):
    def rng(k):
        return np.random.default_rng([seed, data, p, rep, k])

    motion = data <= 2
    n = 144 if motion else 88
    cuts = rng(1)
    a, b = (
        (int(cuts.integers(32, 56)), int(cuts.integers(88, 113)))
        if motion
        else (int(cuts.integers(21, 35)), int(cuts.integers(53, 71)))
    )
    noise = rng(2).random(n) < 0.10
    _, _, ids = hard.draw_balanced(x, y, rng(0), n)
    yield "survey", ids, a, b, noise
    if data != 5:
        return
    source = [np.flatnonzero(y == v) for v in (0, 1)]
    choose = rng(3)
    body = np.sort(np.concatenate([choose.choice(g[32:], 36, replace=False) for g in source]))
    bank = np.stack([g[:32] for g in source], axis=1)
    heads = (bank[:8].flatten(), bank[3::4].flatten(), np.sort(bank.flatten())[:16])
    for arm, head in zip(ARMS[1:], heads, strict=True):
        yield arm, np.r_[head, body], a, b, noise


def trials(data, bank, models):
    x, y, owners, w = bank
    warm = 24 if data <= 2 else 16
    for idx, p in enumerate(sorted(set(owners.tolist()))):
        test = x[owners == p]
        answers = y[owners == p]
        for rep in range(16):
            for arm, ids, a, b, noise in panels(data, test, answers, p, rep):
                points = test[ids]
                history = {}
                for kind, truth, z, changes in worlds(points, answers[ids], warm, a, b, noise):
                    d = observe(models[idx % 20], points, z, w, warm)
                    d["route"] = route(points, z, warm, d)
                    if kind in PAIRS:
                        prefix(history[PAIRS[kind]], d, b + 1)
                    if kind == "masked":
                        prefix(history["fixed"], d, len(ids))
                    history[kind] = d
                    yield dict(
                        data=data,
                        arm=arm,
                        person=p,
                        repeat=rep,
                        warm=warm,
                        pick=ids.tolist(),
                        world=kind,
                        changes=changes,
                        cuts=[a, b],
                        truth=truth.tolist(),
                        reported=z.tolist(),
                        **d,
                    )


def score(r, cell):
    start = r["warm"]
    q = r["route"]
    s = np.asarray(q["state"])
    target = np.array(r["truth"])
    c, h, g = (np.array(v) for v in (r["candidate"], r["local"], r["scoped"]["action"]))
    act = np.asarray(q["pick"])
    new = act == target
    old = g == target
    methods = {k: np.asarray(r[k]) == target for k in ("candidate", "local", "native", "knn48")}
    methods.update(prior=old, ceiling=(h == target) | (c == target))
    methods.update(
        {k: np.asarray(q[k]) == target for k in ("pick", "mixed_prior", "same_only", "direct")}
    )
    mask = np.arange(len(s)) >= start

    def totals(keep):
        return {"n": int(keep.sum()), **{k: int((v & keep).sum()) for k, v in methods.items()}}

    cell.setdefault("all", Counter()).update(totals(mask))
    limit = r["changes"][0] if r["changes"] else start
    by_person = cell.setdefault("people", {}).setdefault(str(r["person"]), Counter())
    by_person.update(totals(np.arange(len(s)) >= limit))
    for i, name in enumerate(NAMES):
        keep = mask & (s == i)
        columns = dict(
            disagree=c != h,
            both_wrong=(h != target) & (c != target),
            shared_only=(c != h) & (c == target),
            local_only=(c != h) & (h == target),
            use=np.asarray(q["use"], bool),
            rescued=new & ~old,
            lost=old & ~new,
            correct=new,
        )
        cell.setdefault(name, Counter()).update(
            n=int(keep.sum()), **{k: int((v & keep).sum()) for k, v in columns.items()}
        )
    cell.setdefault("counts", Counter()).update(streams=1)
    if len(r["changes"]) == 2:
        a, b = r["changes"]
        flag = s == OPPOSITE
        early = not flag[a] and any(flag[a + 1 : a + 9])
        clear = flag[b] and not all(flag[b + 1 : b + 9])
        back = flag[b] and any(s[b + 1 : b + 9] == SAME)
        cell["counts"].update(
            on=int(early), off=int(clear), restored=int(back), paired=int(early and back)
        )


def summarize(group):
    reports = {}
    for kind, names in (
        ("fixed", ("fixed",)),
        ("return", ("reverse", "noisy")),
        ("permanent", ("stay", "stay_noise")),
    ):
        for key in ("local", "prior"):
            columns = []
            for name in names:
                counts = group[name]["people"]
                columns.append(
                    [
                        (v["pick"] - v[key]) / v["n"]
                        for k, v in sorted(counts.items(), key=lambda p: int(p[0]))
                    ]
                )
            d = np.mean(columns, axis=0)
            interval = np.percentile(
                np.random.default_rng(SEED + 1).choice(d, (10000, len(d))).mean(axis=1), [2.5, 97.5]
            ).tolist()
            reports[kind + "/" + key] = dict(
                mean=float(np.mean(d)),
                ci95=interval,
                passed=interval[0] > (-0.02 if kind == "fixed" else 0),
            )
    fixed = group["fixed"]
    rev = group["reverse"]["counts"]
    alerts = dict(
        false=fixed["opposite"]["n"] / fixed["all"]["n"],
        on=rev["on"] / rev["streams"],
        off=rev["off"] / rev["streams"],
        restored=rev["restored"] / rev["streams"],
    )
    passed = (
        all(v["passed"] for v in reports.values())
        and alerts["false"] <= 0.02
        and min(alerts["on"], alerts["off"]) >= 0.90
    )
    return dict(tests=reports, alerts=alerts, passed=passed)


def evaluate(har, motion, phone, out):
    demand(digest(PROTOCOL) == PLAN, "witness protocol")
    out.mkdir(parents=True, exist_ok=False)
    models, _, _ = fixture()
    events = out / "events.jsonl"
    n = ticks = 0
    groups = {}
    with events.open("x", encoding="ascii", newline="\n") as f:
        for data in range(1, 6):
            if data <= 2:
                bank = motion_bank(motion, swapped=data == 2)
            elif data <= 4:
                bank = har_bank(har, swapped=data == 4)[0]
            else:
                bank = participants(phone)[:4]
            for r in trials(data, bank, models):
                cell = groups.setdefault(f"{data}/{r['arm']}", {}).setdefault(r["world"], {})
                score(r, cell)
                n += 1
                ticks += len(r["truth"])
                print(json.dumps(r, sort_keys=True, separators=(",", ":")), file=f)
                if n % 512 == 0:
                    print(data, n, ticks, flush=True)
            print("Completed", data, n, ticks, flush=True)
    checks = {k: summarize(v) for k, v in groups.items()}
    passed = all(v["passed"] for k, v in checks.items() if k.endswith("/survey"))
    demand(digest(PROTOCOL) == PLAN and n == 17664 and ticks == 1726464, "incomplete")
    save(
        out / "witness-route.json",
        dict(
            protocol=PLAN,
            trace=digest(events),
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
    print("Five participant groups", passed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("har", "motion", "phone", "folder"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    evaluate(args.har, args.motion, args.phone, args.folder)
