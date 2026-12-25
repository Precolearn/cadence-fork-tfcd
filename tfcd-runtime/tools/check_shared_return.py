"""Recheck sharing after recovery using native C, scalar histories and explicit 20-step windows."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_local_geometry import geometry
from check_local_witness import control, datasets
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

PLAN = "ea6315be793c1a24937d6ddef7f5b181f9cbdd07e1e13ef56452f76b374f6618"
PRIOR = "bd1df5e9282295433e2f320b54904641a96cc4b53bd4f1e4a3d7224855be529c"
ARMS = ["B", "H", "L", "C", "native", "knn", "witness", "no_start", "no_dip", "no_local", "revive"]
MODES = ["fixed", "fault", "change", "r8", "r20", "r36", "burst", "masked"]


def scalar(h, c, long, motor, neighbor, receipts):
    previous, _ = control(h, c, long, motor, neighbor, receipts)
    rows = []
    state = []
    calls = []
    left = []
    right = []
    large = []
    for i, current in enumerate(receipts):
        b = int(previous[8, i])
        established = i >= 24 and sum(right[:24]) >= 18
        prior = any(i - p <= 24 for p in calls)
        bad = sum(right[-8:]) <= 2 and i >= 24
        good = sum(right[-8:]) >= 6 and i >= 24
        weak = max(sum(left[-8:]), sum(large[-8:])) <= 4
        if bad:
            calls.append(i)
        flags = [
            established,
            established and bad,
            established and prior,
            established and good,
            established and prior and good and weak,
        ]
        state.append(flags)
        items = [b, h[i], long[i], c[i], motor[i], neighbor[i], int(previous[11, i])]
        for gate in (
            good and prior and weak,
            established and good and weak,
            established and good and prior,
            flags[-1],
        ):
            items.append(c[i] if gate else b)
        rows.append(items)
        left.append(h[i] == current)
        right.append(c[i] == current)
        large.append(long[i] == current)
    return np.array(rows, "u1").T, np.array(state, "u1").T


def twins(all_votes, y, k):
    out = []
    for plain, masked in zip(all_votes[0], all_votes[7], strict=True):
        summary = []
        passed = []
        for stream, labels in ((plain, y[0]), (masked, y[-1])):
            bits = [int(stream[t] == labels[t]) for t in range(k, k + 42)]
            summary.append([sum(bits), sum(bits[-20:])])
            passed.append(int(any(sum(bits[t : t + 20]) >= 19 for t in range(23))))
        out.append(
            [summary[0][0], summary[1][0], summary[0][1], summary[1][1], *passed, int(all(passed))]
        )
    return np.array(out, int)


def tally(ledger, choices, flags, owners, truth, start, end):
    seen = False
    low = 0
    net = 0
    for t in range(start, end):
        votes = choices[:, t]
        win = votes == truth[t]
        ledger["matched"] += win
        change = int(win[-1]) - int(win[0])
        if change:
            seen = True
            ledger["improved" if change > 0 else "missed"] += 1
            ledger[owners[t]] += change
            net += change
            low = min(low, net)
        ledger["ready"] += int(flags[-1, t])
        ledger["steps"] += 1
    ledger["used"] += int(seen)
    ledger["prefix_harm"] += int(low < 0)
    ledger["min_prefix"] = min(ledger["min_prefix"], low)
    ledger["min_path"] = min(ledger.get("min_path", net), net)
    ledger["net"] += net
    ledger["better" if net > 0 else "worse" if net < 0 else "equal"] += 1


def export(row, num):
    return dict(
        steps=row["steps"],
        scores=dict(zip(ARMS, row["matched"].tolist(), strict=True)),
        gain=row["net"],
        wins=row["improved"],
        losses=row["missed"],
        paths=[row[key] for key in ("better", "equal", "worse")],
        prefix_harm=row["prefix_harm"],
        ready=row["ready"],
        used=row["used"],
        min_prefix=row["min_prefix"],
        min_path=row["min_path"],
        people=[row[i] for i in range(num)],
    )


def audit(binary, models, groups, points, y, p, shared):
    tape, hardware, results = (hashlib.sha256() for _ in range(3))
    ids = sorted(set(p.tolist()))
    counters = {name: {"full": Counter(), "first": Counter()} for name in MODES}
    for j in (3, 4, 5):
        counters[MODES[j]]["return"] = Counter()
    alerts = {name: [0] * 5 for name in MODES}
    pair = np.zeros((len(ARMS), 7), int)
    for group in groups:
        for i, model in enumerate(models):
            rng = np.random.default_rng((20000 * group + 200 + i, 56))
            picks = np.hstack([rng.choice(np.where(y == v)[0], 340, replace=False) for v in (0, 1)])
            idx = rng.permutation(picks)[:120]
            q = points[idx].astype("<f8")
            likely = shared[idx].tolist()
            owners = [ids.index(int(t)) for t in p[idx]]
            k = 40 + int(np.random.default_rng((25123339, group, i)).integers(21))
            x = np.arange(120) - k
            goals = np.stack(
                [y[idx] ^ ((x >= 0) & (x < length)) for length in (0, 0, 120, 8, 20, 36, 0, 120)]
            ).astype("u1")
            shown = np.stack(
                [y[idx] ^ ((x >= 0) & (x < length)) for length in (0, 1, 120, 8, 20, 36, 8, 0)]
            ).astype("u1")
            tape.update(
                bytes([group, i, k]) + q.tobytes() + bytes(owners) + goals.tobytes() + shown.tobytes()
            )
            block = model.astype("<f8").tobytes() + q.tobytes()
            raw = b"".join(
                subprocess.check_output([binary], input=block + piece.tobytes())
                for piece in np.split(shown, 2)
            )
            hardware.update(raw)
            batch = np.frombuffer(raw, "<u8").reshape(8, 120, 16)
            acts = []
            states = []
            for j, m in enumerate(MODES):
                run = geometry(q, shown[j].astype(int), q[:0], np.zeros(120, int))[0]
                require(np.array_equal(run[0], batch[j, :, 10]), "C local output")
                votes, state = scalar(
                    run[0].tolist(),
                    likely,
                    run[8].tolist(),
                    batch[j, :, 11].tolist(),
                    run[-1].tolist(),
                    shown[j].tolist(),
                )
                acts.append(votes)
                states.append(state)
                alert = next((n for n, row in enumerate(state[1]) if row), None)
                code = (
                    0
                    if not state[0, -1]
                    else 1
                    if alert is None
                    else 2
                    if alert <= k
                    else 3
                    if alert <= k + 8
                    else 4
                )
                alerts[m][code] += 1
                tally(counters[m]["full"], votes, state, owners, goals[j], 24, 120)
                tally(counters[m]["first"], votes, state, owners, goals[j], k, k + 20)
                if j in (3, 4, 5):
                    cut = k + (8, 20, 36)[j - 3]
                    tally(counters[m]["return"], votes, state, owners, goals[j], cut, cut + 20)
            results.update(np.stack(acts).tobytes() + np.stack(states).tobytes())
            pair += twins(acts, goals, k)
    return dict(
        groups=[min(groups), max(groups)],
        people=len(ids),
        paths=len(groups) * 20,
        inputs=tape.hexdigest(),
        native=hardware.hexdigest(),
        decisions=results.hexdigest(),
        alerts=alerts,
        twins=dict(zip(ARMS, pair.tolist(), strict=True)),
        cases={
            m: {tag: export(a, len(ids)) for tag, a in sections.items()}
            for m, sections in counters.items()
        },
    )


def verify(har, wisdm, report):
    base = ROOT / "research"
    require(
        sha(base / "SHARED_RETURN_PROTOCOL.md") == PLAN
        and sha(base / "evidence/local-witness.json") == PRIOR,
        "inputs",
    )
    require(
        sha(har) == "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
        and sha(wisdm) == "6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469",
        "data",
    )
    truth = json.loads(report.read_bytes())
    models = fixture()[0]
    actual = {}
    with TemporaryDirectory() as folder:
        base = Path(folder)
        lib = compile_variant(base, "native")
        binary = base / "verifier"
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-std=c11",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                ROOT / "native",
                ROOT / "tools/local_witness.c",
                lib,
                "-Wl,-rpath," + str(lib.parent),
                "-o",
                binary,
            ],
            check=True,
        )
        for name, old, *params in datasets(har, wisdm):
            record = audit(binary, models, range(old.start + 48, old.stop + 48), *params)
            for key, value in record.items():
                require(value == truth["panels"][name][key], "mismatch " + name + " " + key)
            actual[name] = record
            print(name, "verified", flush=True)
    checks = Counter()
    for panel in actual.values():
        for j, m in enumerate(MODES[:6]):
            part = panel["cases"][m]
            full = part["full"]
            checks["stable"] += int(full["wins"] >= full["losses"])
            checks["personal"] += int(not any(x < 0 for x in full["people"]))
            checks["paths"] += int(full["paths"][2] == 0)
            checks["prefixes"] += int(full["prefix_harm"] == 0)
            if j >= 3:
                checks["improves"] += int(part["return"]["wins"] > part["return"]["losses"])
    require(
        truth
        == dict(
            schema="tfcd.shared-return.v1",
            protocol=PLAN,
            previous=PRIOR,
            panels=actual,
            checks=dict(checks),
        ),
        "summary",
    )
    print(
        "Verified 7,680 native histories, 921,600 actions, admission stages and equal-observation pairs."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("har", "wisdm", "report"):
        p.add_argument(arg, type=Path)
    verify(**vars(p.parse_args()))
