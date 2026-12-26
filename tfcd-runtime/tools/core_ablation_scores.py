"""Paired analysis on an immutable complete run. This file cannot call a policy."""

import argparse
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from core_ablation_eval import preflight, put
from core_ablation_plan import CELLS, FORKS, MAX_DECISIONS, choose, schedule
from fault_eval import demand

from tfcd.artifacts import digest

MAIN = ("fixed/0", "flip/0", "fixed/4", "flip/4")
RETURNS = (300, 560)
CUTS = (160, 300, 420, 560)
LOCAL = ("H24", "H48", "K48", "K192")
TRACES = "c887b8aac94af17f00d0ba54feca6c5842986ac0015ce34f273113bf519ec4b3"


def paired(values, denominator=620):
    v = np.array(values, dtype=np.int64)
    n = len(v)
    if n == 0:
        return dict(n=0, total=0, clear=False)
    out = dict(
        n=n,
        total=int(v.sum()),
        worst=int(v.min()),
        best=int(v.max()),
        wins=int(np.sum(v > 0)),
        losses=int(np.sum(v < 0)),
        mean=round(float(v.mean()), 6),
        clear=False,
    )
    if n >= 2:
        se = float(v.std(ddof=1)) / math.sqrt(n)
        out.update(se=round(se, 6), clear=bool(v.mean() > 2.5 * se))
        if denominator:
            out["band_pp"] = [
                round(float(100 * (v.mean() + a * se) / denominator), 5) for a in (-2.5, 2.5)
            ]
    return out


def recovery(hit):
    """Each position contributes four trials. Count from the first affected answer."""
    series = np.stack([hit[:, t : t + 62] for t in CUTS], axis=1)
    w = np.lib.stride_tricks.sliding_window_view(series, 20, axis=-1).sum(axis=-1) >= 19
    end = np.where(w.any(axis=-1), w.argmax(axis=-1) + 20, 0)
    within = (end >= 20) & (end <= 42)
    stable = within & np.all(w | (np.arange(20, 63) < end[..., None]), axis=-1)
    return dict(by42=int(within.sum()), maintained=int(stable.sum()), times=end.tolist())


def by_person(correct, owner):
    def bucket(lo, hi):
        people = owner[:, lo:hi].reshape(-1)
        hits = correct[:, lo:hi].reshape(-1)
        return {
            str(i): [int(hits[people == i].sum()), int(np.sum(people == i))] for i in np.unique(people)
        }

    return dict(stream=bucket(60, 680), hold=bucket(680, 728))


def verify_path(c, arm, v):
    a, ctx, trig, safe, take, conf, src, epoch, dist, stamp, size, learn, bg = v[:681].astype(np.int64).T
    demand(
        np.max(v[:, [0, 2, 3, 4, 5, 11]]) <= 1 and v[:, 8].max() <= 408 and v[:, 12].max() <= 10, "range"
    )
    demand((ctx < 8).all() and np.array_equal(epoch, trig.cumsum()), "generation sequence")
    queries = np.flatnonzero(c.requested)
    due = queries + c.delay + 1
    demand(
        np.array_equal(np.flatnonzero(src), due) and np.array_equal(src[due], queries + 1),
        "delivery before maturity or missing",
    )
    kept = due[epoch[queries] == np.r_[0, epoch[:-1]][due]]
    demand(
        np.array_equal(np.flatnonzero(take), kept)
        and np.all(trig <= conf)
        and np.all(conf <= take)
        and np.all(learn <= take),
        "causal ownership",
    )
    demand(not v[681:729, [2, 4, 5, 6, 11]].any(), "frozen updates")
    if arm in LOCAL:
        demand(not (epoch + ctx + conf + learn + bg + safe + stamp).any(), "local has foreign state")
        demand(
            np.array_equal(np.minimum(take.cumsum()[:680], int(arm[1:])), size[:680])
            and np.array_equal(size, dist),
            "neighbour budget",
        )
    else:
        stamp0 = np.r_[0, np.maximum.accumulate(src * take)[:-1]]
        demand(
            np.array_equal(stamp, stamp0)
            and np.array_equal(safe, (stamp == 0) | (np.arange(681) + 1 - stamp >= 8)),
            "snapshot age at seal",
        )
        demand(not (v[681:729, [1, 3, 7, 9, 10]] != v[680, [1, 3, 7, 9, 10]]).any(), "unfrozen hold")
        demand(
            not np.any(learn[kept] & (a[src[kept] - 1] != c.y[src[kept] - 1])), "invented teacher success"
        )
        if arm != "N":
            demand(
                np.array_equal(epoch % 2, ctx) and size.max() <= 96 and dist.max() <= 120, "memory limit"
            )
            if arm not in ("G", "P"):
                demand(not (learn + bg).any(), "unexpected background")
    return len(queries)


def fork_row(c, m, v):
    result = []
    for j, cut in enumerate(RETURNS):
        ticks = np.flatnonzero((v[cut : cut + 42, 2] == 1) & (v[cut : cut + 42, 7] >= 2))
        t = int(m[j])
        demand(t == (cut + int(ticks[0]) if ticks.size else 0), "conditional trigger")
        b = v[729 + 126 * j : 729 + 126 * (j + 1)].reshape(3, 42, 13)
        if not t:
            demand(not b.any(), "unregistered fork")
            result.append(None)
            continue
        demand(
            np.array_equal(b[0], v[t : t + 42])
            and np.all(b[:, 0, 2] == 1)
            and np.all(b[:, 0, 6] == b[0, 0, 6])
            and np.all(b[:, :, 6] == b[0, :, 6]),
            "fork agreement",
        )
        hit = b[:, :, 0] == c.y[t : t + 42]
        result.append(
            dict(
                t=t,
                correct=hit.sum(axis=1).tolist(),
                switches=b[:, :, 2].sum(axis=1).tolist(),
                received=b[:, :, 4].sum(axis=1).tolist(),
                local=b[:, :, 3].sum(axis=1).tolist(),
            )
        )
    return result


def forks(paths):
    positions = [np.array([f["correct"] for f in pair if f]) for pair in paths]
    observed = [a for a in positions if len(a)]

    def contrasts(j):
        # Pool repeated returns within position. Use totals for the effect
        # per position and means for a check under unequal opportunities.
        totals = [(a[:, 0] - a[:, j]).sum() for a in observed]
        avgs2 = [2 * (a[:, 0] - a[:, j]).sum() // len(a) for a in observed]
        return dict(position=paired(totals, None), twice_mean=paired(avgs2, 84))

    return dict(
        rows=paths,
        eligible=len(observed),
        returns=sum(map(len, observed)),
        clear=contrasts(1),
        invert=contrasts(2),
    )


def compare(hit, actions, a, b):
    x, y = hit[a], hit[b]
    d = x.astype(int) - y
    change = actions[a] != actions[b]
    stats = paired(d[:, 60:680].sum(1))
    stats.update(
        disagree=int(change[:, 60:680].sum()),
        headroom=int((~y[:, 60:680]).sum()),
        hold=int(d[:, 680:].sum()),
        prefix=int(min(0, d[:, :680].cumsum(1).min())),
    )
    demand(
        abs(stats["total"]) <= stats["disagree"] and stats["total"] <= stats["headroom"], "gain ceiling"
    )
    idx = np.r_[300:320, 560:580]
    stats["return20"] = paired(d[:, idx].sum(1), 40)
    return stats


def summarize(track, delay, group, cases):
    choices = list(group)
    batch = [cases[f"{track}/{delay}/{i:02}"] for i in range(20)]
    y = np.array([s.y for s in batch])
    owner = np.array([s.owner for s in batch])
    actions = {a: np.concatenate((v[:, :680, 0], v[:, 681:729, 0]), axis=1) for a, v in group.items()}
    hit = {a: actions[a] == y for a in choices}
    if "L" in group:
        demand(np.array_equal(actions["S"], actions["L"]), "negative control")
    for i in range(20):
        swaps = np.flatnonzero(group["C"][i, :681, 2])
        stop = int(swaps[1]) if len(swaps) > 1 else 681
        demand(
            np.array_equal(group["C"][i, :stop], group["R"][i, :stop])
            and (stop == 681 or group["R"][i, stop, 2]),
            "C/R before second exit",
        )
    summary = {}
    for a, v in group.items():
        h = hit[a]
        score = h[:, 60:680].sum(axis=1)
        dif = h[:, :680].astype(int) - hit["H24"][:, :680]
        prefix = np.minimum(0, dif.cumsum(axis=1).min(axis=1))
        paths = v[:, :681, :].astype(np.int64)
        issued = paths[:, :680]
        check = paths[:, :, 6] > 0
        source = np.maximum(paths[:, :, 6] - 1, 0)
        was_local = np.take_along_axis(paths[:, :, 3], source, axis=1) > 0
        paid = check & (source >= 64)
        on = paths[:, :, 2] > 0
        kept = paths[:, :, 4] > 0
        clipped = issued[:, :, 3] > 0
        equal = actions["H24"][:, :680] == actions[a][:, :680]
        demand(equal[clipped].all(), "H24 did not own expired decisions")
        summary[a] = dict(
            correct=int(score.sum()),
            rows=score.tolist(),
            hold=h[:, 680:].sum(axis=1).tolist(),
            worst=int(score.min()),
            worst_prefix=int(prefix.min()),
            prefix=prefix.tolist(),
            breached=int((prefix < -1).sum()),
            all_steps=int(h[:, :680].sum()),
            return20=int(h[:, np.r_[300:320, 560:580]].sum()),
            checks=int(check.sum()),
            accepted=int(kept.sum()),
            old=int((check & ~kept).sum()),
            switch=int(on[:, :680].sum()),
            at_close=int(on[:, 680].sum()),
            conflict=int(paths[:, :, 5].sum()),
            trained=int(paths[:, :, 11].sum()),
            fallback=int(clipped.sum()),
            from_local=int((on & was_local).sum()),
            after64=dict(
                paid=int(paid.sum()),
                local=int((paid & was_local).sum()),
                accepted=int((paid & kept).sum()),
                local_accepted=int((paid & kept & was_local).sum()),
                conflicts=int((paid & kept & (paths[:, :, 5] > 0)).sum()),
                switches=int((paid & on).sum()),
                local_switches=int((paid & on & was_local).sum()),
            ),
            dist=int(issued[:, :, 8].sum()),
            max_dist=int(paths[:, :, 8].max()),
            max_size=int(paths[:, :, 10].max()),
            background=int(issued[:, :, 12].sum()),
            max_background=int(paths[:, :, 12].max()),
            flush_dist=int(paths[:, 680, 8].sum()),
            flush_background=int(paths[:, 680, 12].sum()),
            hold_dist=int(v[:, 681:729, 8].sum()),
            hold_background=int(v[:, 681:729, 12].sum()),
        )
        if track == "founders":
            summary[a]["recovery"] = recovery(h)
        if owner.any():
            summary[a]["people"] = by_person(h, owner)
    pairs = [
        ("C", "S"),
        ("R", "C"),
        ("V", "C"),
        ("V", "S"),
        ("R", "V"),
        ("R", "S"),
        ("H48", "H24"),
        ("K48", "H48"),
        ("K192", "K48"),
    ]
    if "L" in group:
        pairs.extend([("L", "S"), ("G", "L"), ("P", "G")])
    pairs.extend((a, b) for a in choices for b in ("H24", "K48", "K192") if a != b)
    compare_all = {a + "-" + b: compare(hit, actions, a, b) for a, b in dict.fromkeys(pairs)}
    return dict(arms=summary, pairs=compare_all)


def decide(cells, branch):
    def ok(v):
        return v["total"] >= 62 and v["clear"]

    def joint(pair):
        conditions = {k: cells[k]["pairs"][pair] for k in MAIN}
        return all(v["total"] >= 0 for v in conditions.values()) and any(
            all(ok(conditions[f"{t}/{lag}"]) for lag in (0, 4)) for t in ("fixed", "flip")
        )

    strong = all(
        ok(cells[f"flip/{d}"]["pairs"]["R-C"]) and cells[f"fixed/{d}"]["pairs"]["R-C"]["total"] >= -62
        for d in (0, 4)
    )
    shared = [f"{t}/{d}" for t in ("flip", "partial") for d in (0, 4)]
    early = all(cells[k]["pairs"]["R-" + a]["return20"]["clear"] for k in shared for a in "CV")
    cover = all(branch[k]["eligible"] >= 15 for k in shared)
    benefit = all(branch[k][p]["position"]["clear"] for k in shared for p in ("clear", "invert"))
    arms = {}
    for a in cells["fixed/0"]["arms"]:
        found = all(
            cells["founders/" + str(d)]["arms"][a]["recovery"]["maintained"] == 80 for d in (0, 4)
        )
        stable = all(c["arms"][a]["worst_prefix"] >= -1 for c in cells.values() if a in c["arms"])
        score = all(cells[k]["arms"][a]["correct"] >= cells[k]["arms"]["K48"]["correct"] for k in MAIN)
        arms[a] = dict(
            founders=found, prefix=stable, beats_or_ties_k48=score, eligible=found and stable and score
        )
    nested = {p: joint(p) and arms[p[0]]["founders"] for p in ("L-S", "G-L", "P-G")}
    return dict(
        dual=strong,
        early=early,
        coverage=cover,
        forks=benefit,
        reuse=strong and early and cover and benefit,
        components=nested,
        arms=arms,
        promotion=False,
        blockers=["seen_subjects", "independent_auditor", "qualified_hardware", "formal_acceptance"],
    )


def score(har, path):
    cases, contract = preflight(har)
    manifest = json.loads((path / "manifest.json").read_bytes())
    data = path / "history.gz"
    route = json.loads((path / "routing.json").read_bytes())
    demand(
        (path / "completed.json").is_file()
        and digest(data) == manifest["archive"]
        and digest(path / "routing.json") == manifest["routing"]
        and route["base"] == "S"
        and json.loads((path.parent / "reservation.json").read_bytes())["evidence"] == contract,
        "unsealed study",
    )
    raw = defaultdict(lambda: defaultdict(list))
    splits = defaultdict(list)
    memory = {}
    queries = total = 0
    chain = hashlib.sha256()
    with gzip.open(data, "rb") as f:
        for _, c, a in schedule(cases):
            key = f"{c.track}/{c.delay}"
            frame = f.read(48 + 981 * 26)
            demand(len(frame) == 48 + 981 * 26, "short trace")
            chain.update(f"{a}/{c.name}".encode() + frame)
            meta = np.frombuffer(frame, dtype="<u8", count=6)
            v = np.frombuffer(frame, dtype="<u2", offset=48).reshape(981, 13)
            sizes = meta[2:].tolist()
            demand(memory.setdefault(a, sizes) == sizes, "allocation drift")
            queries += verify_path(c, a, v)
            total += 728 + 126 * int(np.count_nonzero(meta[:2]))
            if a == "R" and c.track in FORKS:
                splits[key].append(fork_row(c, meta, v))
            else:
                demand(not v[729:].any() and not meta[:2].any(), "fork without a slot")
            if c.track in ("flip", "partial"):
                ref = cases[f"fixed/{c.delay}/{c.i:02}"]
                different = np.flatnonzero((c.y[:680] != ref.y[:680]) & c.requested)
                first = int(different[0]) + 1 + c.delay
                demand(
                    np.array_equal(v[:first], raw[f"fixed/{c.delay}"][a][c.i][:first]),
                    "future label affected a decision",
                )
            raw[key][a].append(v[:729])
        demand(not f.read(1), "appended traces")
    demand(
        manifest["trajectory"] == chain.hexdigest() == TRACES
        and total == manifest["counts"]["decisions"] <= MAX_DECISIONS,
        "study fingerprint",
    )
    cells = {}
    for t, d in CELLS:
        k = f"{t}/{d}"
        cells[k] = summarize(t, d, {a: np.stack(v) for a, v in raw[k].items()}, cases)
    branches = {k: forks(paths) for k, paths in splits.items()}
    demand(
        sum(x["returns"] for x in branches.values()) == manifest["counts"]["forks"], "fork attribution"
    )
    changes = {}
    for key in MAIN:
        d = cells[key]["arms"]
        gains = [int(a - b) for a, b in zip(d["R"]["rows"], d["C"]["rows"], strict=True)]
        demand(gains == route["deltas"][key], "routing rows")
        changes[key.split("/")[0], int(key[-1])] = gains
    gates = decide(cells, branches)
    demand(not gates["dual"] and not choose(changes), "routing")
    return dict(
        manifest=manifest,
        contract=contract,
        layout=memory,
        queries=queries,
        route=route,
        cells=cells,
        forks=branches,
        decision=gates,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("record", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = score(args.har, args.record)
    put(args.out, result)
    print(result["manifest"]["counts"], "paid", result["queries"], "base", result["route"]["base"])
