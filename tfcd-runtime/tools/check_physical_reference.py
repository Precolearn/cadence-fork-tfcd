"""Reconstruct the recording split and check sensor classifiers with an augmented least-squares fit."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import har_eval
import numpy as np
import pocket_eval
import validity_inputs as inputs
from check_reference import OBSERVABLES, history_neighbors, replay
from check_validity import ROOT, require, sha

PLAN = "2f02353cf612ad50be1e8e1493662ccc82b3b6e997a7b74e723714be016c0080"


def part(z, name):
    total, y, _ = har_eval.load(z, name)

    def load(field):
        with z.open(f"UCI HAR Dataset/{name}/{field}_{name}.txt") as f:
            return np.loadtxt(f)

    ps = load("subject").astype(int)
    used = []
    for p in np.unique(ps):
        ids = np.concatenate([np.flatnonzero((ps == p) & (y == bit))[::2] for bit in (3, 4)])
        a = {tuple(row[:64].flat) for row in total[ids]}
        b = {tuple(row[64:].flat) for row in total[ids]}
        require(not a & b, "overlap")
        used.extend(ids)

    def stack(sensor):
        return np.stack([load(f"Inertial Signals/body_{sensor}_{axis}")[used] for axis in "xyz"])

    def features(t):
        means = t.sum(axis=2) / 128
        std = np.sqrt(((t - means[:, :, None]) ** 2).sum(axis=2) / 128)
        return np.vstack((means, std)).T

    body = stack("acc")
    gravity = total[used].transpose(2, 0, 1) - body
    return (
        ps[used],
        y[used] - 3,
        dict(body=features(body), gyro=features(stack("gyro")), gravity=features(gravity)),
    )


def solve(train, y, test):
    mean, scale = train.mean(0), train.std(0)
    A = np.column_stack([(train - mean) / scale, np.ones(len(y))])
    coef = np.linalg.lstsq(np.vstack([A, np.eye(7)[:6]]), np.r_[y, np.zeros(6)], rcond=None)[0]
    return ((test - mean) / scale) @ coef[:6] + coef[6] >= 0.5


def sensors(har, report):
    with ZipFile(har) as base, ZipFile(io.BytesIO(base.read("UCI HAR Dataset.zip"))) as z:
        a, b = part(z, "train"), part(z, "test")
    ps = np.r_[b[0], a[0]]
    y = np.r_[b[1], a[1]]
    votes = {k: np.r_[solve(a[2][k], a[1], b[2][k]), solve(b[2][k], b[1], a[2][k])] for k in a[2]}
    votes["majority"] = np.median(list(votes.values()), axis=0)
    masks = {"all": ps > 0, "original": np.isin(ps, b[0]), "swapped": np.isin(ps, a[0])}
    masks.update({str(i): ps == i for i in range(1, 31)})
    require(set(masks) == set(report["counts"]), "people")
    ok = dict.fromkeys(votes, True)
    for k, group in masks.items():
        for label, mask in (("all", group), ("sit", group & (y == 0)), ("stand", group & (y == 1))):
            data = report["counts"][k][label]
            n = int(mask.sum())
            count = {}
            for name, v in votes.items():
                count[name] = int((v[mask] != y[mask]).sum())
                require(
                    data["n"] == n
                    and data["correct"][name] == n - count[name]
                    and data["opposite"][name] == count[name],
                    "complement",
                )
                if label == "all" and count[name] / n > 0.01:
                    ok[name] = False
            for pair in ("gyro_gravity", "gyro_body", "gravity_body"):
                i, j = pair.split("_")
                errors = int(((votes[i] != y) & (votes[j] != y) & mask).sum())
                excess = (errors * n - count[i] * count[j]) / (n * n)
                joint = data["joint"][pair]
                require(
                    joint["wrong"] == errors and abs(joint["excess"] - excess) < 1e-12, "shared errors"
                )
    require(report["under_one_percent"] == ok, "error cap")


def indices(person, y, later, lengths):
    g = np.random.default_rng([25122513, person])
    warm = g.permutation([0] * 12 + [1] * 12)
    held = g.permutation([0] * 15 + [1] * 15)
    per_class = [np.flatnonzero(y == bit) for bit in (0, 1)]
    ids = []
    for phase, labels in enumerate((warm, held)):
        counts = (
            [0, 0] if phase == 0 else ([lengths[person, 5], lengths[person, 6]] if later else [12, 12])
        )
        for bit in labels:
            ids.append(int(per_class[bit][counts[bit]]))
            counts[bit] += 1
    return ids


def check(folder, har, motion):
    path = folder / "events.jsonl"
    r = json.loads((folder / "physical-reference.json").read_bytes())
    require(
        sha(path) == r["trace"]
        and sha(har) == r["har"] == har_eval.SHA
        and sha(motion) == r["motion"] == pocket_eval.SHA
        and sha(ROOT / "research/PHYSICAL_REFERENCE_PROTOCOL.md") == r["protocol"] == PLAN,
        "hash",
    )
    sensors(har, r["sensors"])
    with ZipFile(motion) as z:
        lengths = {
            (p, tr): len(pocket_eval.accel(z, name)) // 128
            for (p, k, tr), name in pocket_eval.files(z).items()
            if k in (3, 4)
        }
    groups = {}
    with path.open() as f:
        for swap in (False, True):
            bank = inputs.banks(har, motion, swap)["motion"]
            for p in sorted(bank):
                x, y, shared = bank[p]
                for split in ("within", "across"):
                    ids = indices(p, y, split == "across", lengths)
                    geometry = inputs.geometry(x[ids], 24)
                    match = history_neighbors(x[ids], 24)
                    for name in ("fixed", "reverse", "masked"):
                        row = json.loads(next(f))
                        require(
                            (row["person"], row["study"], row["world"], row["pick"], row["warm"])
                            == (p, split, name, ids, 24),
                            "mixing",
                        )
                        if name == "fixed":
                            baseline = row
                        if name == "masked":
                            require(all(baseline[k] == row[k] for k in OBSERVABLES), "hidden changes")
                        expected = y[ids]
                        if name != "fixed":
                            expected[29:43] ^= 1
                        require(
                            row["truth"] == expected.tolist()
                            and row["changes"] == ([] if name == "fixed" else [29, 43])
                            and row["reported"] == (expected if name == "reverse" else y[ids]).tolist()
                            and row["vote"] == shared[ids].tolist(),
                            "votes or schedule",
                        )
                        inputs.verify_votes(row, geometry)
                        cell = groups.setdefault(split, {"shared": {}})["shared"].setdefault(name, {})
                        replay(row, match, cell)
        require(not f.read() and r["groups"] == groups, "experimental counts")
    for split, v in groups.items():
        fixed = v["shared"]["fixed"]
        reverse = v["shared"]["reverse"]
        fraction = fixed["events"]["warning"] / (30 * 24)
        on, off = [
            sum(v for k, v in reverse[name].items() if k.isdigit() and 1 <= int(k) <= 8) / 24
            for name in ("warn", "reset")
        ]
        require(
            r["history"][split]
            == {
                "false_fraction": fraction,
                "detect8": on,
                "clear8": off,
                "pass": fraction <= 0.02 and min(on, off) >= 0.90,
            },
            "thresholds",
        )
    print("Verified both sensor folds and 144 streams", r["history"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("har", type=Path)
    cli.add_argument("motion", type=Path)
    args = cli.parse_args()
    check(args.folder, args.har, args.motion)
