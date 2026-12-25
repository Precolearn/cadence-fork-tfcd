"""Score sealed decisions only. Truth, participant IDs and change points stay in the evaluator."""

import json
from collections import Counter

import numpy as np
from feedback_eval import holm

SEED = 25122501
TESTS = (
    ("fixed", "candidate", -0.02),
    ("fixed", "local", -0.02),
    ("changed", "candidate", 0.0),
    ("changed", "local", 0.0),
    ("changed", "recent", 0.0),
)


def delay(flags, start, stop, target):
    """Number of new outcomes until the desired state is visible before a choice."""
    if flags[start] == target:
        return "already"
    hits = np.flatnonzero(flags[start + 1 : stop] == target)
    return str(1 + int(hits[0])) if len(hits) else "missed"


def phases(row):
    t = np.arange(len(row["truth"]))
    scored = t >= row["warm"]
    early, middle = np.zeros_like(scored), np.zeros_like(scored)
    cuts = row["changes"]
    for i, start in enumerate(cuts):
        early[start : start + 8] = True
        if i % 2 == 0:
            middle[start : cuts[i + 1] if i + 1 < len(cuts) else len(t)] = True
    return dict(all=scored, early=early, rest=scored & ~early, changed=middle)


def delays(cell, row, name, flags, target, offset):
    hist = cell.setdefault(name, Counter())
    cuts = [*row["changes"], len(flags)]
    for i in range(offset, len(cuts) - 1, 2):
        hist[delay(flags, cuts[i], cuts[i + 1], target)] += 1


def support_counts(row, h):
    warm = row["warm"]
    ok = h["established"].astype(bool)
    local_ok = h["local_established"].astype(bool)
    alarm = h["alarm"].astype(bool)
    counts = dict(
        unproven=int((~ok[warm:]).sum()),
        local_unproven=int((~local_ok[warm:]).sum()),
        ever=int(h["admitted"][-1] & 1),
        local_ever=int(h["admitted"][-1] >> 1),
    )
    if row["world"] == "late":
        start = row["changes"][0]
        counts["new_support"] = int(not ok[start] and counts["ever"])
    if row["world"] in ("reverse", "noisy", "brief", "partial", "masked"):
        a, b = row["changes"]
        ready = ok[a] and not alarm[a]
        detected = ready and np.any(alarm[a + 1 : min(b, a + 9)])
        counts.update(
            ready=int(ready),
            detected=int(detected),
            cycle=int(detected and alarm[b] and np.any(~alarm[b + 1 : b + 9])),
            expired_at_return=int(alarm[b]),
        )
    return counts


def accumulate(cell, row, history):
    h = {k: np.asarray(v) for k, v in history.items()}
    y, local, forced = (np.asarray(row[k]) for k in ("truth", "local", "forced"))
    c = np.where(forced, local, h["vote"])
    alarms, bad_local, use = (h[k].astype(bool) for k in ("alarm", "local_alarm", "use"))
    votes = dict(
        candidate=c,
        local=local,
        gate=h["gate"],
        knn48=np.asarray(row["knn48"]),
        recent=np.where(h["margin"] > 0, c, local),
        relative=np.where(h["margin"] >= 2, c, local),
        veto=np.where(alarms, local, c),
        invert=c ^ (alarms & (forced == 0)),
    )
    masks = phases(row)
    if "first" in h:
        votes["first"] = h["first"]
        cell.setdefault("support", Counter()).update(support_counts(row, h))
        masks["return8"] = np.zeros(len(y), dtype=bool)
        if len(row["changes"]) == 2:
            b = row["changes"][1]
            masks["return8"][b : b + 8] = True
    people = cell.setdefault("by_person", {})
    counts = people.setdefault(str(row["person"]), Counter())
    for name, mask in masks.items():
        hits = {k: int(np.sum(mask & (v == y))) for k, v in votes.items()}
        hits["n"] = int(mask.sum())
        cell.setdefault(name, Counter()).update(hits)
        if name == "all":
            counts.update(hits)
    scored = masks["all"]
    different = scored & (local != c)
    # On a binary disagreement exactly one side gains. Agreement never counts as a rescue.
    events = {
        "forced": forced,
        "alarm": alarms,
        "local_alarm": bad_local,
        "both_alarm": alarms & bad_local,
        "review": h["review"],
        "use": use,
        "both_wrong": (local != y) & (c != y),
        "disagree": different,
        "adopt": different & use,
        "saved_vs_local": different & use & (c == y),
        "lost_vs_local": different & use & (local == y),
        "saved_vs_candidate": different & ~use & (local == y),
        "lost_vs_candidate": different & ~use & (c == y),
    }
    totals = cell.setdefault("events", Counter())
    totals.update({k: int(np.sum(scored & v.astype(bool))) for k, v in events.items()})
    totals.update(streams=1, ever_alarm=int(np.any(scored & alarms)))
    buckets = {
        "both_bad": alarms & bad_local,
        "candidate_bad": alarms & ~bad_local,
        "local_bad_win": ~alarms & bad_local & use,
        "local_bad_wait": ~alarms & bad_local & ~use,
        "advantage": ~alarms & ~bad_local & use,
        "default": ~alarms & ~bad_local & ~use,
    }
    for name, mask in buckets.items():
        where = different & mask
        cell.setdefault("disagreements", {}).setdefault(name, Counter()).update(
            n=int(where.sum()),
            candidate=int(np.sum(where & (c == y))),
            gate=int(np.sum(where & (h["gate"] == y))),
        )
    delays(cell, row, "detect", alarms, True, 0)
    delays(cell, row, "clear", alarms, False, 1)
    delays(cell, row, "fallback", use, False, 0)
    delays(cell, row, "reuse", use, True, 1)


def tally_checks(cell, row, audit):
    alert = np.asarray(audit["alarm"], dtype=bool)
    scored = np.arange(len(alert)) >= row["warm"]
    cell.setdefault("events", Counter()).update(
        streams=1,
        n=int(scored.sum()),
        alarms=int(np.sum(scored & alert)),
        ever_alarm=int(np.any(scored & alert)),
        checks=sum(i is not None for i in audit["labels"]),
    )
    delays(cell, row, "detect", alert, True, 0)
    delays(cell, row, "clear", alert, False, 1)


def difference(group, test, baseline):
    worlds = ("fixed",) if test == "fixed" else ("reverse", "noisy")
    dist = []
    for world in worlds:
        rows = group["shared"][world]["by_person"]
        dist.append([(rows[k]["gate"] - rows[k][baseline]) / rows[k]["n"] for k in sorted(rows, key=int)])
    return np.mean(dist, axis=0)


def within(hist, limit=8):
    return sum(hist.get(str(i), 0) for i in range(1, limit + 1)) / sum(hist.values())


def compare(groups, *, qualified=False, seed=SEED):
    results = []
    signs = 1 - 2 * ((np.arange(4096)[:, None] >> np.arange(12)) & 1)
    for test, other, bound in TESTS:
        delta = difference(groups["motion"], test, other)
        har = difference(groups["har"], test, other)
        if len(delta) != 12 or len(har) != (21 if qualified else 9):
            raise ValueError("wrong paired unit")
        shifted = delta - bound
        boot = np.random.default_rng(seed + int(qualified)).choice(delta, (10000, 12)).mean(axis=1)
        results.append(
            dict(
                test=test,
                other=other,
                bound=bound,
                motion=float(delta.mean()),
                har=float(har.mean()),
                ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                p=float(np.mean(signs @ shifted >= shifted.sum() - 1e-12)),
            )
        )
    for row, p in zip(results, holm([r["p"] for r in results]), strict=True):
        row["p_holm"] = p
        row["pass"] = row["ci95"][0] > row["bound"] and p < 0.05 and row["har"] > row["bound"]
    sensors = {}
    for data in ("motion", "har"):
        shared = groups[data]["shared"]
        fixed, reverse = shared["fixed"], shared["reverse"]
        false = fixed["events"]["alarm"] / fixed["all"]["n"]
        on, off = within(reverse["detect"]), within(reverse["clear"])
        sensors[data] = {
            "false_fraction": false,
            "detect8": on,
            "clear8": off,
            "pass": false <= 0.02 and min(on, off) >= 0.9,
        }
    eligible = all(row["pass"] for row in results) and all(s["pass"] for s in sensors.values())
    return dict(tests=results, sensors=sensors, eligible=eligible)


def summarize(path, *, qualified=False):
    groups, audits = {}, {}
    ticks = streams = 0
    with path.open(encoding="ascii") as f:
        for line in f:
            row = json.loads(line)
            data, world = row["data"], row["world"]
            streams += 1
            ticks += len(row["truth"])
            for name, history in row["histories"].items():
                cell = groups.setdefault(data, {}).setdefault(name, {}).setdefault(world, {})
                accumulate(cell, row, history)
            for name, audit in row["checks"].items():
                cell = audits.setdefault(data, {}).setdefault(name, {}).setdefault(world, {})
                tally_checks(cell, row, audit)
    return dict(
        streams=streams, ticks=ticks, groups=groups, audits=audits, **compare(groups, qualified=qualified)
    )
