"""Reconstruct the clock and both pre-receipt projections for the mode interventions."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_closed_alert import FLAGS, actor_sources, controls, verify_votes
from check_validity import ROOT, require, sha
from context_lock_build import build

from tfcd.artifacts import fixture

OLD = ROOT / "research/evidence/closed-alert.json"
ORDER = "CERS"
KEYS = [0, 1, 3, 2, 7, 8]


def mismatches(a, b):
    indices = np.flatnonzero(a != b)
    return int(indices[0]) if len(indices) else -1


def compare(a, b):
    return [mismatches(a[i], b[i]) for i in KEYS]


def eligible(row):
    return [t for t in range(676) if row[1, t] and row[10, t] and row[11, t] and row[7, t] == row[8, t]]


def decode(raw, n):
    return np.unpackbits(np.frombuffer(raw, "u1").reshape(-1, n, 85)[:, :, ::-1], axis=2)[
        :, :, ::-1
    ].astype(bool)


def reconstruct(row, lib, m, x, truth, held, phase, policy, j, run):
    actions = row[:12].copy()
    if j >= 0:
        require(row[1, j] and row[7, j] == row[8, j] and row[10, j] and row[11, j], "origin")
        actions[9, j] = not actions[9, j]
    arrived = controls(actions, "C" if policy == "C" else "E", phase, -1, truth, None)
    for k in np.flatnonzero(arrived):
        flag = row[9, k]
        if policy in "RS" and row[10, k] and row[11, k] and row[7, k] == row[8, k]:
            flag = (row[12, k] == row[13, k]) if policy == "S" else (row[12, k] != row[13, k])
        require(row[14, k] == flag and row[4, k] == row[12 + int(flag), k], "mode at settlement")
    require(not row[12:, ~arrived].any(), "premature")
    if not run:
        return 0
    actions[9] = row[14]
    verify_votes(lib, m, x, held, actions, policy, arrived, row[12:14])
    return 1


def compute(i, raw, prior, lib):
    phase, owner = (1, 17) if i == 80 else divmod(i, 20)
    models, x, _ = fixture()
    held = x[(owner + 10) % 20]
    test = x[owner]
    y = test[:, 1] > test[:, 0]
    for t in [160, 296, 416, 560] if i == 80 else [160, 300, 420, 560]:
        y[t:] = ~y[t:]
    target = held[:, 1] > held[:, 0]
    rows = decode(raw, 15)
    ref = decode(prior, 12)
    require(np.array_equal(rows[0, :12], ref[2]) and np.array_equal(rows[1, :12], ref[4]), "anchors")
    c, e, r, s = rows[:4]
    same = [not any(t >= 0 for t in compare(a, b)) for a, b in [(c, e), (r, c), (s, e), (s, c), (r, e)]]
    measure = []
    steps = 0
    for arm, name in zip(rows[:4], ORDER, strict=True):
        steps += reconstruct(arm, lib, models[owner], test, y, held, phase, name, -1, True)
        delta = np.cumsum(arm[0] == y) - np.cumsum(e[0] == y)
        measure.append(
            list(
                map(
                    int,
                    [
                        (arm[0] == y).sum(),
                        arm[1].sum(),
                        arm[3].sum(),
                        (arm[2] == target).sum(),
                        min(0, delta.min()),
                    ],
                )
            )
        )
    result = [[], []]
    identity = [set(), set()]
    position = 4
    for side, base in enumerate((c, e)):
        sampled = False
        for j in eligible(base):
            probe = rows[position]
            position += 1
            require(
                np.array_equal(probe[[0, 1, 7, 8], : j + 5], base[[0, 1, 7, 8], : j + 5])
                and np.array_equal(probe[3:7, :j], base[3:7, :j]),
                "time travel",
            )
            require(np.array_equal(base[12:14, : j + 1], probe[12:14, : j + 1]), "early divergence")
            diff = compare(probe, base)
            restored = max(compare(probe, rows[1 - side])) == -1
            changed = max(diff) >= 0
            if restored and changed:
                identity[side].add(j)
            need = changed or not sampled
            sampled |= not changed
            steps += reconstruct(probe, lib, models[owner], test, y, held, phase, "CE"[side], j, need)
            result[side].append(
                [
                    j,
                    int((probe[0] == y).sum()) - measure[side][0],
                    diff[0],
                    diff[2],
                    int(np.count_nonzero(probe[2] ^ base[2])),
                    int(probe[12, j] == probe[13, j]),
                    int(restored),
                    int(not changed),
                ]
            )
    require(position == len(rows), "unvisited row")
    a, b, u, v = np.asarray(measure)[:, :4]
    return steps, dict(
        phase=phase,
        founder=owner + 200,
        shift=i == 80,
        values=measure,
        first=[compare(p, e) for p in rows[:4]],
        effects=result,
        paired=sorted(identity[0] & identity[1]),
        parts=[z.tolist() for z in (u - b, v - b, (a - u) - (v - b), a - b)],
        same=same,
    )


def aggregate(rows):
    equalities = [sum(r["same"][i] for r in rows) for i in range(5)]
    total = np.sum([r["values"] for r in rows], axis=0).tolist()
    counts = []
    for j in range(4):
        total[j][4] = min(r["values"][j][4] for r in rows)
    for side in range(2):
        group = [v for r in rows for v in r["effects"][side]]
        counts.append(
            [
                len(group),
                sum(x[2] != -1 for x in group),
                sum(x[3] != -1 for x in group),
                sum(x[4] != 0 for x in group),
                sum(x[7] for x in group),
                sum(x[5] for x in group if x[2] != -1),
            ]
        )
    return dict(
        totals=total,
        parts=np.sum([r["parts"] for r in rows], axis=0).tolist(),
        same=equalities,
        replay_only=equalities[1:3] == [len(rows)] * 2,
        store_only=equalities[3:] == [len(rows)] * 2,
        counts=counts,
        paired=sum(len(r["paired"]) > 0 for r in rows),
    )


def verify(folder, reference, report, workers):
    plan = sha(ROOT / "research/MODE_SITE_PROTOCOL.md")
    manifest = json.loads((folder / "sites.json").read_bytes())
    tape = folder / "sites.gz"
    previous = reference / "routes.gz"
    counts = manifest["groups"]
    require(
        1 <= workers <= 8
        and sha(previous) == json.loads(OLD.read_bytes())["tape"]["archive"]
        and len(counts) == 81
        and all(4 <= n <= 1356 for n in counts),
        "inputs",
    )
    stamp = hashlib.sha256()
    rows = []
    n = 0
    with (
        TemporaryDirectory() as tmp,
        gzip.open(tape, "rb") as g,
        gzip.open(previous, "rb") as old,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        lib = build(Path(tmp) / "projection", *actor_sources("m7"))
        jobs = []
        for i, width in enumerate(counts):
            b = g.read(1275 * width)
            stamp.update(b)
            require(len(b) == 1275 * width, "group")
            jobs.append(pool.submit(compute, i, b, old.read(8160), lib))
        require(not g.read(1), "extra")
        for i, job in enumerate(jobs, 1):
            steps, r = job.result()
            n += steps
            rows.append(r)
            if i % 20 == 0 or i == 81:
                print(i, n, flush=True)
    require(
        manifest
        == dict(
            schema="tfcd.mode-site-inputs.v1",
            protocol=plan,
            parent=sha(OLD),
            driver=sha(ROOT / "tools/mode_site.c"),
            order=list(ORDER),
            channels=[*FLAGS, "again_mixed", "again_local", "replay_mode"],
            groups=counts,
            archive=sha(tape),
            trace=stamp.hexdigest(),
        ),
        "record",
    )
    result = dict(
        schema="tfcd.mode-site.v1",
        protocol=plan,
        tape=manifest,
        fields=["score", "queries", "accepted", "hold", "floor_E"],
        first=["issued", "schedule", "admission", "retention", "J", "L"],
        effect=[
            "j",
            "score_change",
            "first_action",
            "first_admission",
            "hold_changes",
            "same_replay",
            "matches_other",
            "unchanged",
        ],
        parts=["R-E", "S-E", "interaction", "C-E"],
        same=["CE", "RC", "SE", "SC", "RE"],
        counts=["sites", "action", "admitted", "hold", "unchanged", "action_after_equal"],
        summary=aggregate(rows),
        rows=rows,
    )
    require(result == json.loads(report.read_bytes()), "independent report")
    print("Verified", sum(counts), "histories including", n, "full two-vote projections.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "reference", "report"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    verify(**vars(p.parse_args()))
