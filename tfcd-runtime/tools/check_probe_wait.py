"""Audit all probe policies, including zero-action histories, from independently replayed results."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_fork_clock import ENDS
from check_fork_forecast import describe, fingerprint, ready, reconstruct
from check_probe_wait_clock import audit
from check_validity import ROOT, require, sha

NAMES = "ACQWFPOD"


def selected(observations, rules):
    groups = {k: [] for k in ("sample", "fixed", "warning", "forecast")}
    for k, points in enumerate(observations):
        if k // 4 % 2 == 0:
            continue
        warned = False
        chosen = False
        for j, obs in enumerate(points):
            token = k, j, int(obs[0])
            groups["sample" if j < 16 else "fixed"].append(token)
            if j >= 16:
                continue
            if not warned and obs[9]:
                groups["warning"].append(token)
                warned = True
            if not chosen and ready(rules[1 + obs[10], 0]):
                groups["forecast"].append(token)
                chosen = True
    return groups


def aggregate(items, effects, paths):
    rows = np.array(items, dtype="<i2").reshape(-1, 3)
    k, j, _ = rows.T
    a = effects[k, j]
    summary = {}
    for b, arm in enumerate(NAMES):
        issued = extra = failed = 0
        switches = np.full((len(rows), 2), 100)
        for u, (r, s, _) in enumerate(items):
            record = paths[r, s, b]
            if record[0] & 2:
                issued += 1
                extra += int(not paths[r, s, 0, 0] & 2)
                failed += int(not record[4] & 64)
            local = np.flatnonzero(record & 4)
            different = local[(record[local] & 1) != ((record[local] >> 3) & 1)]
            if local.size:
                switches[u, 0] = local[0]
            if different.size:
                switches[u, 1] = different[0]
        totals = []
        for t, h in enumerate(ENDS):
            d = a[:, t, b].copy()
            d[:, :4] -= a[:, t, 0, :4]
            phases = [0] * 4
            founders = [0] * 10
            scenes = [0] * 4
            for (r, _, _), v in zip(items, d, strict=True):
                points = int(v[-1])
                phases[r // 80] += points
                founders[(r // 8) % 10] += points
                scenes[r % 4] += points
            totals.append(
                dict(
                    metrics=describe(d) if len(rows) else [0] * 10,
                    phase=phases,
                    founder=founders,
                    scene=scenes,
                    local=int(sum(switches[:, 0] < h)),
                    changed=int(sum(switches[:, 1] < h)),
                )
            )
        summary[arm] = dict(issued=issued, extra=extra, failed=failed, windows=totals)
    main = summary["F"]["windows"][0]
    net = [int(sum(a[:, 0, i, 5].astype(int))) for i in range(8)]
    flags = dict(
        nonempty=bool(items),
        net=net[4] > max(*net[:4], net[5]),
        phases=not any(x < 0 for x in main["phase"]),
        founders=not any(x < 0 for x in main["founder"]),
        floor=main["metrics"][-1] == 0,
    )
    return dict(
        n=len(items),
        arms=summary,
        parts=[net[2] - net[0], net[3] - net[2], net[4] - net[3]],
        checks=flags,
        advance=all(flags.values()),
        selected=fingerprint(rows),
    )


def verify(cases, meta, saved):
    lock = json.loads((ROOT / "research/evidence/fork-forecast-lock.json").read_bytes())
    # The training oracle reads A at zero and C at two. The old one-turn action is unused.
    earlier, metrics, _ = cases[0]
    result, rules = reconstruct(earlier[:, :, None, :], metrics[:, :, :, [0, 0, 1]])
    for key in ("targets", "parameters"):
        require(result[key] == lock["models"][0][key], "old training sample")
    output = []
    for base, (obs, eff, branches) in zip([271226, 281226], cases, strict=True):
        groups = selected(obs, rules)
        panels = {name: aggregate(items, eff, branches) for name, items in groups.items()}
        output.append(
            dict(base=base, panels=panels, effects=fingerprint(eff), observations=fingerprint(obs))
        )
    expected = dict(
        schema="tfcd.probe-wait.v1",
        tape=meta,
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
        horizons=ENDS,
        versions=output,
        advance=all(v["panels"]["forecast"]["advance"] for v in output),
    )
    require(expected == json.loads(saved.read_bytes()), "recomputed decisions and effects")
    require(sha(saved) == sha(ROOT / "research/evidence/probe-wait.json"), "published evidence")
    print("Verified 640 streams, 15,360 forks, 122,880 continuations, 160 API probes and all effects.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "parent", "saved"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    verify(*audit(args.folder, args.parent, args.workers), args.saved)
