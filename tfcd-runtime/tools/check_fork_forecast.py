"""Recalculate each forecast with integer pooling and every decision on the clock audit."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from check_fork_clock import ENDS, audit, random
from check_validity import require, sha


def fingerprint(data, fmt="<i2"):
    return hashlib.sha256(np.asarray(data, fmt).tobytes()).hexdigest()


def reconstruct(observations, effects):
    counts = np.zeros(25, int)
    totals = np.zeros((25, 5, 4), int)
    scored = []
    for k, row in enumerate(observations):
        if (k // 4) % 2:
            continue
        for q in range(16):
            cell = int(row[q, 0, 10]) + 1
            labels = []
            for d, h in enumerate(ENDS):
                m = effects[k, q, d]
                net = int(m[2, 5])
                labels.append([h - int(m[0, 0]) > h // 10, net > 0, net < 0, net])
            scored.append(labels)
            for j in (0, cell):
                counts[j] += 1
                totals[j] += np.array(labels, int)
    fits = [[int(n), a.tolist()] for n, a in zip(counts, totals, strict=True)]
    rules = np.zeros((25, 5, 4, 2), "<i8")
    for d in range(5):
        for f in range(4):
            num = int(totals[0, d, f]) + (f < 3)
            den = int(counts[0]) + 2 * (f < 3)
            rules[0, d, f] = num, den
            for b in range(1, 25):
                rules[b, d, f] = num * 8 + int(totals[b, d, f]) * den, (int(counts[b]) + 8) * den
    probs = rules[observations[..., 10] + 1]
    model = dict(
        parameters=fits,
        observations=fingerprint(observations),
        predictions=fingerprint(probs, "<i8"),
        targets=fingerprint(scored, "<i4"),
    )
    return model, rules


def avg(values):
    return round(math.fsum(values) / len(values), 9)


def reliability(labels, scores, warning):
    scores.append([0.9 if w else 0.1 for w in warning])
    stats = {}
    for name, row in zip(["cells", "delayed", "constant", "warning"], scores, strict=True):
        stats[name] = [
            avg([(p - y) ** 2 for p, y in zip(row, labels, strict=True)]),
            avg([-math.log(p if y else 1 - p) for p, y in zip(row, labels, strict=True)]),
        ]
    bins = []
    for b in range(10):
        pts = [i for i, x in enumerate(scores[0]) if int(x * 10) == b]
        if pts:
            bins.append([b, len(pts), sum(labels[i] for i in pts), avg([scores[0][i] for i in pts])])
    flags = [o for o, w in zip(labels, warning, strict=True) if w]
    ok = all(stats["cells"][j] < stats[k][j] for j in [0, 1] for k in ("constant", "delayed"))
    return dict(
        events=sum(labels),
        n=len(labels),
        scores=stats,
        bins=bins,
        false_alarm=flags.count(False),
        missed=sum(labels) - sum(flags),
        improved=ok,
    )


def describe(items):
    a = np.asarray(items, int).reshape(-1, 6)
    return [
        *(a[:, :4].sum(0).tolist()),
        int(sum(a[:, 5])),
        int(min(a[:, 4])),
        *[
            int(x)
            for x in [
                (a[:, 5] > 0).sum(),
                (a[:, 5] < 0).sum(),
                (a[:, 5] == 0).sum(),
                (a[:, 4] < -1).sum(),
            ]
        ],
    ]


def section(x, o, r, h):
    arms = {name: describe(x[:, :, j]) for j, name in enumerate("AOCBD")}
    c, b, d = [q[4] for q in [arms["C"], arms["B"], arms["D"]]]
    effect = dict(arms=arms, parts=[b, d, c - b - d, c], rows=fingerprint(x))
    slots = o.reshape(-1, 2, 11)
    events = x.reshape(-1, 5, 6)
    gains = list(map(int, events[:, 2, 5]))
    truth = [[int(t[0, 0]) < h - h // 10 for t in events], [q > 0 for q in gains]]
    pred = {}
    for k, name in ((0, "risk"), (1, "gain"), (3, "net4_mse")):
        current = [float(v[0]) / int(v[1]) for v in r[:, k]]
        rows = [[current[1 + v[j, 10]] for v in slots] for j in range(2)] + [[current[0]] * len(events)]
        if k == 3:
            pred[name] = [avg([(s - t) ** 2 for s, t in zip(a, gains, strict=True)]) for a in rows]
        else:
            pred[name] = reliability(truth[k], rows, slots[:, 0, 9].tolist())
    return dict(effect=effect, **pred)


def ready(cell):
    (p, n), (g, a), (loss, b), (v, _) = cell.tolist()
    return 4 * p >= n and g * b > loss * a and v > 0


def policies(test, observed, effects, r):
    data = {}
    for key in ["both", "risk", "alarm", "delayed", "random", "none"]:
        decisions = np.zeros((160, 9), "<i2")
        by_p = [0] * 4
        by_i = [0] * 10
        by_w = [0] * 4
        metrics = []
        for num, k in enumerate(test):
            p, i, w = k // 80, (k // 4) % 20, k % 4
            planned = int(random(p, i, 2).integers(0, 16))
            for j in range(16):
                now, old = observed[num, j]
                odds = r[now[10] + 1]
                if not {
                    "both": ready(odds),
                    "alarm": bool(now[9]),
                    "risk": odds[0, 0] * 4 >= odds[0, 1],
                    "delayed": ready(r[1 + old[10]]),
                    "random": j == planned,
                    "none": False,
                }[key]:
                    continue
                pair = effects[num, j]
                diff = pair[2].copy()
                diff[:4] -= pair[0, :4]
                metrics.append(diff)
                decisions[num] = [*diff, 1, now[0], j]
                gain = int(diff[5])
                by_p[p] += gain
                by_i[i // 2] += gain
                by_w[w] += gain
                break
        data[key] = dict(
            chosen=len(metrics),
            metrics=describe(metrics) if metrics else [0] * 10,
            phase=by_p,
            founder=by_i,
            scene=by_w,
            selection=fingerprint(decisions),
        )
    return data


def grade(obs, results, rules):
    ix = [j for j in range(320) if (j // 4) % 2]
    subset = results[ix]
    main = subset[:, :16, 0, 2, 5]
    cells = obs[ix]
    panels = []
    signs = []
    for d, h in enumerate(ENDS):
        rr = rules[:, d]
        part = subset[:, :, d]
        points = section(part[:, :16], cells[:, :16], rr, h)
        fixed = section(part[:, 16:], cells[:, 16:], rr, h)
        choices = policies(ix, cells, part, rr)
        route = choices["both"]
        tests = {
            "risk": points["risk"]["improved"],
            "gain": points["gain"]["improved"],
            "net": route["metrics"][4] > max(v["metrics"][4] for k, v in choices.items() if k != "both"),
            "phases": not any(x < 0 for x in route["phase"]),
            "founders": not any(x < 0 for x in route["founder"]),
            "floor": route["metrics"][5] > -2,
        }
        panels.append(
            dict(
                h=h,
                sample=points,
                fixed=fixed,
                policies=choices,
                checks=tests,
                advance=all(tests.values()),
            )
        )
        other = part[:, :16, 2, 5]
        signs.append(
            [int(np.count_nonzero(other[main > 0] < 0)), int(np.count_nonzero(other[main < 0] > 0))]
        )
    return dict(outcomes=fingerprint(results), panels=panels, signs=signs)


def validate(cases, tape, lock, saved):
    models = []
    computed = {}
    for k, (obs, values) in zip(["N", "T"], cases, strict=True):
        params, rules = reconstruct(obs, values)
        models.append(params)
        computed[k] = grade(obs, values, rules)
    witness = dict(
        schema="tfcd.fork-forecast-lock.v1",
        tape=tape,
        fields=[
            "time",
            "mixed",
            "recent",
            "checks8",
            "errors8",
            "errors32",
            "outstanding",
            "used",
            "admitted",
            "alert",
            "cell",
        ],
        horizons=ENDS,
        models=models,
    )
    require(witness == json.loads(lock.read_bytes()), "all prior parameters, input signals and forecasts")
    result = dict(
        schema="tfcd.fork-forecast.v1",
        lock=sha(lock),
        measures=["hits", "queries", "admitted", "pending", "prefix", "net4"],
        columns=[
            "hits",
            "queries",
            "admitted",
            "pending",
            "net4",
            "prefix",
            "positive",
            "negative",
            "tied",
            "below",
        ],
        versions=computed,
    )
    require(result == json.loads(saved.read_bytes()), "policy effects and calibration")
    print("Verified 640 streams, 15,360 anchors, 76,800 branches, 160 API replays and five horizons.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "lock", "saved"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    validate(*audit(a.folder, a.workers), a.lock, a.saved)
