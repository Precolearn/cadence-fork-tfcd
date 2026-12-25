"""Check selection with individual running counters and independent four-branch C replay."""

import argparse
import hashlib
import io
import json
import subprocess
from collections import Counter
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from capacity_build import compile_variant
from check_context_lock import bank
from check_local_geometry import geometry
from check_validity import ROOT, require, sha
from check_window_identity import read_archive

from tfcd.artifacts import fixture

PLAN = "f52184aa19f1e090ae7d1ff5f86e8c745e66245302ee4263c85635716e56d5ee"
PREVIOUS = "c4e7f08e40b4298b69e8e2e1a7e8958697b8fdbcdf37c4b29028c6eab59d7a81"
TREE = "bcdb6247a804b6217cad8fc27bb3f9047a44886b3d9b6076e76381d5c75e15d2"
OPTIONS = [
    "H",
    "C",
    "L",
    "native",
    "knn",
    "recent",
    "agree",
    "shared4",
    "long7",
    "agree7",
    "agree4",
    "choice",
    "oracle",
]
WORLDS = ("fixed", "fault", "change", "return")


def fit(x, y, q):
    design = np.c_[x, np.ones(len(x))]
    coef = np.linalg.lstsq(np.vstack([design, np.eye(5)[:4]]), np.r_[y, np.zeros(4)], rcond=None)[0]
    scores = np.c_[q, np.ones(len(q))] @ coef
    require(np.all(np.abs(scores - 0.5) > 1.0e-10), "unstable shared decision")
    return (scores > 0.5).astype("u1")


def datasets(har, wisdm):
    (tr, u), (te, v) = bank(har)
    left = np.where((u == 3) | (u == 4))[0]
    right = np.where((v == 3) | (v == 4))[0]
    with ZipFile(har) as outer, ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:
        people = np.loadtxt(io.BytesIO(z.read("UCI HAR Dataset/test/subject_test.txt")), dtype=int)
    yield (
        "har",
        range(86, 102),
        te[right],
        v[right] - 3,
        people[right],
        fit(tr[left], u[left] - 3, te[right]),
    )
    raw = read_archive(wisdm)
    for device, size, start in (
        ("phone", 21, 102),
        ("watch", 21, 110),
        ("phone", 30, 118),
        ("watch", 30, 126),
    ):
        (x, y, p, keep), _ = raw[device]
        target = (p <= 1629) if size == 30 else (p > 1629)
        train = x[keep & ~target]
        inputs = (x - train.mean(axis=0)) / train.std(axis=0)
        b = inputs[keep & target]
        answer = fit(inputs[keep & ~target], y[keep & ~target], b)
        yield device + str(size), range(start, start + 8), b, y[keep & target], p[keep & target], answer


def control(h, c, long, a, knn, replies):
    actions = []
    diagnostics = []
    history = []
    for local, shared, old, motor, near, j in zip(h, c, long, a, knn, replies, strict=True):
        past = history[-8:]
        ok = sum(r[0] for r in past)
        right = sum(r[1] for r in past)
        enough = sum(r[2] for r in past) > 6
        allowed = right > 3
        match = shared == old
        ready = enough and allowed and match
        diagnostics.append([enough, allowed, ready])
        switch = [right > ok, match, allowed, enough, match and enough, match and allowed, ready]
        picks = [local, shared, old, motor, near]
        for index, flag in enumerate(switch):
            offer = old if index == 3 else shared
            picks.append(offer if flag and len(history) >= 24 else local)
        actions.append(picks)
        history.append([int(local == j), int(shared == j), int(old == j)])
    return np.asarray(actions, dtype="u1").T, np.asarray(diagnostics, dtype="u1").T


def count(account, seq, flags, owner, key, start, stop):
    old = account["gain"]
    gap, change, possible = 0, 0, 0
    for t in range(start, stop):
        label = key[t]
        h, c = seq[0, t], seq[1, t]
        use = seq[11, t] != h
        diff = h != c
        require(not use or diff, "not a choice")
        points = int(seq[11, t] == label) - int(h == label)
        gap += int(diff)
        change += int(use)
        possible += int(c == label) - int(h == label)
        account["gain"] += points
        account[("user", int(owner[t]))] += points
        account["total"] += 1
        account["oracle"] += int(label in (h, c))
        for col, answer in zip(OPTIONS[:-1], seq[:, t], strict=True):
            account[col] += int(answer == label)
        for j, bit in enumerate(
            [
                diff,
                use,
                points > 0,
                points < 0,
                h != label and c == label and not use,
                h == c and h != label,
                *flags[:, t],
            ]
        ):
            account[("count", j)] += int(bit)
    account["random"] += Fraction(change * possible, gap or 1)
    account["win" if account["gain"] > old else "loss" if account["gain"] < old else "draw"] += 1


def compile_totals(a, size):
    prof = [a["user", i] for i in range(size)]
    stats = [a["win"], a["draw"], a["loss"]]
    return dict(
        total=a["total"],
        scores={name: a[name] for name in OPTIONS},
        counts=[a["count", i] for i in range(9)],
        histories=stats,
        people=prof,
        random=str(a["random"]),
        gain=a["gain"],
        above=str(a["gain"] - a["random"]),
        beats=a["gain"] > max(0, a["random"]),
        long_value=a["choice"] >= a["long7"],
        safe=all(v >= 0 for v in prof),
        all_paths=a["loss"] == 0,
    )


def replay(binary, models, groups, points, y, who, shared):
    wire, design, decision = (hashlib.sha256() for _ in range(3))
    stats = {key: {"all": Counter(), "first": Counter()} for key in WORLDS}
    stats["return"]["restored"] = Counter()
    people = sorted(set(who.tolist()))
    for g in groups:
        for i, m in enumerate(models):
            rng = np.random.default_rng((20000 * g + 200 + i, 56))
            ids = np.hstack([rng.choice(np.where(y == j)[0], 340, replace=False) for j in (0, 1)])
            order = rng.permutation(ids)[:120]
            k = 40 + int(np.random.default_rng((25122761, g, i)).integers(38))
            q = points[order].astype("<f8")
            c = shared[order]
            owner = [people.index(int(idx)) for idx in who[order]]
            truth = np.tile(y[order], (4, 1)).astype("u1")
            truth[2, k:] = 1 - truth[2, k:]
            truth[3, k : k + 20] = 1 - truth[3, k : k + 20]
            shown = truth.copy()
            shown[1, k] ^= 1
            design.update(
                bytes([g, i, k]) + q.tobytes() + bytes(owner) + truth.tobytes() + shown.tobytes()
            )
            raw = subprocess.check_output(
                [binary], input=m.astype("<f8").tobytes() + q.tobytes() + shown.tobytes()
            )
            require(len(raw) == 4 * 120 * 128, "C response size")
            wire.update(raw)
            rows = np.frombuffer(raw, "<u8").reshape(4, 120, 16)
            require(np.all(rows[:, :, 10:12] <= 1), "native actions")
            for j, name in enumerate(WORLDS):
                votes = geometry(q, shown[j].astype(int), q[:0], np.zeros(120, int))[0]
                require(np.array_equal(votes[0], rows[j, :, 10]), "native H")
                seq, flags = control(
                    rows[j, :, 10].tolist(),
                    c.tolist(),
                    votes[8].tolist(),
                    rows[j, :, 11].tolist(),
                    votes[-1].tolist(),
                    shown[j].tolist(),
                )
                decision.update(seq.tobytes() + flags.tobytes())
                part = stats[name]
                count(part["all"], seq, flags, owner, truth[j], 24, 120)
                count(part["first"], seq, flags, owner, truth[j], k, k + 20)
                if j == 3:
                    count(part["restored"], seq, flags, owner, truth[j], k + 20, k + 40)
    return dict(
        inputs=design.hexdigest(),
        wire=wire.hexdigest(),
        decisions=decision.hexdigest(),
        paths=len(groups) * 20,
        population=len(people),
        groups=[min(groups), max(groups)],
        cases={
            name: {scope: compile_totals(vals, len(people)) for scope, vals in parts.items()}
            for name, parts in stats.items()
        },
    )


def verify(har, wisdm, report):
    home = ROOT / "research"
    tree = home / "evidence/tree-alarm.json"
    require(
        sha(tree) == TREE
        and sha(home / "evidence/local-geometry.json") == PREVIOUS
        and sha(home / "LOCAL_WITNESS_PROTOCOL.md") == PLAN,
        "references",
    )
    refs = json.loads(tree.read_bytes())["trace"]["selection"]
    require(sha(har) == refs["har"] and sha(wisdm) == refs["wisdm"], "archives")
    data = json.loads(report.read_bytes())
    models = fixture()[0]
    panels = {}
    with TemporaryDirectory() as folder:
        base = Path(folder)
        lib = compile_variant(base, "native")
        binary = base / "witness"
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-std=c11",
                "-fno-fast-math",
                "-Werror",
                "-Wall",
                "-Wextra",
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
        for tag, *args in datasets(har, wisdm):
            actual = replay(binary, models, *args)
            for field, value in actual.items():
                require(value == data["panels"][tag][field], "mismatch " + tag + " " + field)
            panels[tag] = actual
            print(tag, "verified", flush=True)
    gate = dict(long_value=0, all_paths=0, beats=0, safe=0, timing=0)
    for panel in panels.values():
        for name, row in panel["cases"].items():
            for key in ("beats", "safe", "all_paths", "long_value"):
                gate[key] += int(row["all"][key])
            if name == "return":
                gate["timing"] += int(row["first"]["gain"] >= 0) + int(row["restored"]["gain"] >= 0)
    require(
        data
        == dict(
            schema="tfcd.local-witness.v1",
            protocol=PLAN,
            tree=TREE,
            previous=PREVIOUS,
            panels=panels,
            passed=gate,
        ),
        "summary",
    )
    print("Verified 3,840 guarded replays, 460,800 live decisions and 20 choice panels.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("har", "wisdm", "report"):
        p.add_argument(arg, type=Path)
    verify(**vars(p.parse_args()))
