"""Personal handover controls. Only the frozen donor has seen anyone else."""

import argparse
import json
from collections import Counter, deque
from pathlib import Path

import numpy as np
from applicability_models import Neighbors
from check_disjoint import draw, parse
from check_substitution import retrieve, route
from check_validity import ROOT, require, sha
from disjoint_eval import banks, selection
from fault_eval import save
from handover_eval import REFERENCE, SOURCE
from quorum_eval import pack
from substitution_eval import providers

PLAN = "214c5d8805d270816100f00fca8d9595a98183ffeaf5befc63d570c73018223f"
PROTOCOL = ROOT / "research/PERSONAL_PROTOCOL.md"
METHODS = (
    "local",
    "short",
    "both",
    "dual",
    "matched",
    "dual_start",
    "matched_start",
    "dual_route",
    "matched_route",
    "dual_covered",
    "matched_covered",
)
PERIODS = ("all", "cold", "ready", "after", "onset", "second")
LAG = 4


def subjects(har, donor):
    table = providers(donor)
    pools = banks(har)
    again = list(parse(har))
    for side, (x, y, who) in enumerate(pools):
        other = pools[1 - side][0]
        center, scale = other.mean(0), other.std(0)
        require(
            all(np.array_equal(a, b) for a, b in zip(pools[side], again[side], strict=True)), "raw people"
        )
        for rep in range(3):
            for i in range(20):
                idx = selection(y, rep, i, side)
                features = (x[idx] - center) / scale
                rows = draw(again[side], side, rep, i, center, scale)
                require(
                    all(
                        np.array_equal(a, b)
                        for a, b in zip((features, y[idx], who[idx]), rows, strict=True)
                    ),
                    "held row",
                )
                users = np.unique(who[idx])
                require(len(users) == 15 and all(p % 2 == side for p in users), "people")
                for p in users:
                    shuffled = np.flatnonzero(who[idx] == p)
                    ordered = shuffled[np.argsort(idx[shuffled])]
                    require(len(ordered) >= 16 and np.all(np.diff(idx[ordered]) > 0), "order")
                    for timeline, k in (("file", ordered), ("shuffled", shuffled)):
                        choices = {
                            past: {m: table[side, past, rep, i][m][k] for m in ("dual", "matched")}
                            for past in ("fixed", "reversing")
                        }
                        yield (side, rep, i, int(p), timeline), features[k], y[idx[k]], choices


def ballot(y, noise):
    result = np.zeros(len(y), dtype=int)
    paid = 0
    for t in range(1, len(y), 2):
        count = [0, 0]
        for error in noise[t]:
            label = int(y[t]) ^ int(error < 0.01)
            count[label] += 1
            paid += 1
            if count[label] == 3:
                result[t] = label
                break
    mask = np.arange(len(y)) % 2
    votes = noise < 0.01
    wrong = votes.sum(axis=1) >= 3
    cost = 1 + np.argmax(np.cumsum(votes == wrong[:, None], axis=1) == 3, axis=1)
    require(paid == int(mask @ cost) and np.array_equal(result, (y ^ wrong) * mask), "ballot")
    return mask, result, paid


def personal(x, mask, answers):
    long, short = Neighbors(64), Neighbors(16)
    history = deque(maxlen=3)
    seen = set()
    counts = []
    views = []
    qualified = []
    for t, point in enumerate(x):
        h = long.predict(point)
        s = short.predict(point)
        a = s if sum(history) > 0 else h
        views.append((h, s, a))
        counts.append(len(long.rows))
        qualified.append(counts[-1] >= 5 and len(seen) == 2)
        j = t - LAG
        if j >= 0 and mask[j]:
            bit = int(answers[j])
            prev, fast, issued = views[j]
            history.append(int(fast == bit) - int(prev == bit))
            seen.add(bit)
            for memory in (long, short):
                memory.learn(x[j], issued, issued == bit)
    h, s, local = np.array(views).T
    count = np.searchsorted(np.flatnonzero(mask), np.arange(len(x)) - LAG)
    require(np.array_equal(np.minimum(count, 64), counts), "early availability")
    require(
        np.array_equal(h, retrieve(x, mask, answers, LAG, 64, False))
        and np.array_equal(s, retrieve(x, mask, answers, LAG, 16, False))
        and np.array_equal(local, route(s, h, mask, answers, LAG)),
        "local actions",
    )
    known = np.r_[0, np.cumsum(answers[mask == 1])][count]
    covered = (count >= 5) & (known > 0) & (known < count)
    require(np.array_equal(covered, qualified), "support")
    return dict(local=h, short=s, both=local), count, covered, len(seen) < 2


def decisions(local, count, covered, providers, mask, answers):
    result = dict(local)
    b = local["both"]
    for name, c in providers.items():
        result[name] = c
        start, adaptive, guarded = [], [], []
        recent = deque(maxlen=3)
        for t, value in enumerate(c):
            cold = count[t] < 5
            start.append(value if cold else b[t])
            adaptive.append(value if cold or sum(recent) > 0 else b[t])
            guarded.append(b[t] if covered[t] else value)
            j = t - LAG
            if j >= 0 and mask[j]:
                recent.append(int(c[j] == answers[j]) - int(b[j] == answers[j]))
        mixed = np.where(count < 5, c, route(c, b, mask, answers, LAG))
        require(
            np.array_equal(start, np.where(count < 5, c, b))
            and np.array_equal(adaptive, mixed)
            and np.array_equal(guarded, np.where(covered, b, c)),
            "handover",
        )
        result[name + "_start"] = start
        result[name + "_route"] = adaptive
        result[name + "_covered"] = guarded
    return np.stack([result[k] for k in METHODS])


def segments(fixed, count):
    n = len(fixed)
    t = np.arange(n)
    changed = np.flatnonzero(fixed != fixed[0])
    second = int(changed[0]) if changed.size else n
    return (
        np.ones(n, dtype=bool),
        count < 5,
        count >= 5,
        t >= n // 2,
        (t >= n // 2) & (t < n // 2 + 8),
        (t >= second) & (t < second + 8),
    )


def collect(cell, p, actions, fixed, y, count, covered, missing, mask, paid):
    keep = np.stack(segments(fixed, count))
    first = int(np.flatnonzero(count >= 5)[0])
    stats = cell.setdefault("observations", Counter())
    stats.update(
        streams=1,
        no_second=int(not keep[-1].any()),
        one_at_five=int(not covered[first]),
        only_one=int(missing),
        queries=int(mask.sum()),
        votes=paid,
    )
    changed = actions != actions[METHODS.index("both")]
    right = actions == y
    score = np.stack((right, changed, right & changed)).astype(np.int64) @ keep.T.astype(np.int64)
    cell.setdefault("counts", np.zeros_like(score))[:] += score
    cell.setdefault("n", np.zeros(len(PERIODS), dtype=int))[:] += keep.sum(axis=1)
    personal_stats = cell.setdefault("people", {}).setdefault(p, np.zeros((2, 4), dtype=int))
    for pos, part in enumerate((slice(None), slice(None, first))):
        # Score each named baseline again from the prefix to check the mask-based counts.
        personal_stats[pos] += np.array(
            [
                len(y[part]),
                *[
                    np.count_nonzero(actions[METHODS.index(name), part] == y[part])
                    for name in ("dual_start", "both", "matched_start")
                ],
            ]
        )
    require(np.array_equal(score[:, :, 0], score[:, :, 1] + score[:, :, 2]), "phase partition")
    require(
        np.array_equal(score[0] - score[0, METHODS.index("both")], 2 * score[2] - score[1]),
        "binary accounting",
    )


def metrics(cell):
    people = cell.pop("people")
    n = cell.pop("n")
    score = cell.pop("counts")
    stats = cell["observations"]
    require(
        len(people) == 15 and n[0] == 40800 and stats["streams"] == 900 and 2 * stats["queries"] <= 40800,
        "population",
    )
    table = {}
    for idx, group in enumerate(PERIODS):
        column = score[:, :, idx]
        table[group] = dict(
            n=int(n[idx]),
            hits=dict(zip(METHODS, column[0].tolist(), strict=True)),
            uses=dict(zip(METHODS, column[1].tolist(), strict=True)),
            wins=dict(zip(METHODS, column[2].tolist(), strict=True)),
        )
    tests = {}
    for i in (0, 1):
        matrix = np.stack([people[p][i] for p in sorted(people)])
        total = matrix.sum(axis=0)
        row = table[PERIODS[i]]
        require(
            total.tolist()
            == [row["n"], *[row["hits"][name] for name in ("dual_start", "both", "matched_start")]],
            "reader weighting",
        )
        for j, base in ((2, "both"), (3, "matched")):
            delta = (matrix[:, 1] - matrix[:, j]) / matrix[:, 0]
            sample = np.random.default_rng(25122607).choice(delta, (10000, 15))
            ci = np.percentile(sample.mean(1), [2.5, 97.5])
            tests[PERIODS[i] + "/" + base] = dict(
                net=int(total[1] - total[j]),
                mean=round(float(delta.mean()), 12),
                ci95=ci.round(12).tolist(),
                passed=bool(ci[0] > 0),
            )
    relative = all(tests[k + "/both"]["passed"] for k in ("all", "cold"))
    return dict(
        observations=stats,
        periods=table,
        tests=tests,
        relative=relative,
        specific=all(v["passed"] for v in tests.values()),
    )


def evaluate(har, donor, folder):
    require(sha(PROTOCOL) == PLAN and sha(REFERENCE) == SOURCE, "design")
    prior = json.loads(REFERENCE.read_bytes())
    require(sha(donor) == prior["trace"] and sha(har) == prior["har"], "immutable sources")
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "events.jsonl"
    groups = {}
    n = ticks = 0
    with path.open("x", encoding="ascii", newline="\n") as f:
        for keys, x, fixed, sources in subjects(har, donor):
            side, rep, i, p, order = keys
            noise = np.random.default_rng([25122606, p, rep, i]).random((len(x), 5))
            reversal = fixed.copy()
            reversal[len(x) // 2 :] ^= 1
            saved = {}
            for world, target in (("fixed", fixed), ("reversing", reversal), ("masked", reversal)):
                mask, answers, paid = ballot(reversal if world == "reversing" else fixed, noise)
                local, count, covered, missing = personal(x, mask, answers)
                for past, donors in sources.items():
                    actions = decisions(local, count, covered, donors, mask, answers)
                    if world == "fixed":
                        saved[past] = (actions, answers, paid)
                    else:
                        baseline, bits, votes = saved[past]
                        diff = np.flatnonzero(answers != bits)
                        stop = int(diff[0]) + LAG + 1 if len(diff) else len(x)
                        require(
                            (world != "masked" or not len(diff))
                            and paid == votes
                            and np.array_equal(baseline[:, :stop], actions[:, :stop]),
                            "anticipation",
                        )
                    key = f"{order}/{side}/{past}/{world}"
                    collect(
                        groups.setdefault(key, {}),
                        p,
                        actions,
                        fixed,
                        target,
                        count,
                        covered,
                        missing,
                        mask,
                        paid,
                    )
                    row = dict(
                        key=keys,
                        past=past,
                        world=world,
                        steps=len(x),
                        answers=pack(answers),
                        votes=paid,
                        decisions=pack(actions),
                    )
                    print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=f)
                    ticks += len(x)
                    n += 1
            if n % 3600 == 0:
                print("Replayed", n, ticks, flush=True)
    require(n == 21600 and ticks == 979200 and len(groups) == 24 and sha(PROTOCOL) == PLAN, "coverage")
    checks = {k: metrics(v) for k, v in groups.items()}
    summary = {}
    for order in ("file", "shuffled"):
        cells = [v for k, v in checks.items() if k.startswith(order + "/") and k.endswith("/fixed")]
        require(len(cells) == 4, "comparison coverage")
        summary[order] = {m: sum(v[m] for v in cells) for m in ("relative", "specific")}
    save(
        folder / "personal.json",
        dict(
            protocol=PLAN,
            source=SOURCE,
            trace=sha(path),
            streams=n,
            ticks=ticks,
            methods=list(METHODS),
            groups=checks,
            summary=summary,
        ),
    )
    print("Fixed settings passed out of four", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("har", "donor", "out"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    evaluate(a.har, a.donor, a.out)
