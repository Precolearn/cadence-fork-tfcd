"""Independently verify the matched histories, native trajectory and post-change effects."""

import argparse
import json
from collections import Counter
from pathlib import Path

import har_eval
import numpy as np
import pocket_eval
import validity_inputs as inputs
from check_late_audit import step
from check_reference import OBSERVABLES, history_neighbors, replay
from check_scope import grade
from check_validity import PEOPLE, ROOT, SWAPPED, require, sha, verify_tests

from tfcd.artifacts import fixture
from tfcd.session import AuditSession

LOCK = "93f62a1451a1416be02737c54c799554d73d9c4d3ef18f5f0de46c74275c41a6"
WORLDS = ("fixed", "reverse", "stay", "noisy", "stay_noise", "partial", "stay_partial", "masked")


def independent(a, b, reference, observed, partial):
    y = np.asarray(reference)
    for name in WORLDS:
        truth = y.copy()
        recurring = name in ("reverse", "partial", "noisy")
        stop = b if recurring else len(truth)
        if name != "fixed":
            truth[a:stop] ^= partial[a:stop] if "partial" in name else 1
        report = truth.copy()
        if name == "masked":
            report = y
        if name in ("noisy", "stay_noise"):
            report[observed] = 1 - report[observed]
        yield (
            name,
            truth.tolist(),
            report.tolist(),
            [a, b] if recurring else [] if name == "fixed" else [a],
        )


def matched(history, other, limit):
    for key in (*OBSERVABLES, "native", "strict"):
        require(history[key][:limit] == other[key][:limit], f"inconsistent {key}")
    for key, values in history["scoped"].items():
        require(values[:limit] == other["scoped"][key][:limit], "history mismatch")


def totals(row, model, x, cell):
    state = AuditSession(model, guarded=True)
    s = row["scoped"]
    a, b = row["cuts"]
    for i, y in enumerate(row["truth"]):
        seen = row["reported"][i - 1] if i else None
        action = step(state, x, seen, i).action
        require(action == row["native"][i], "native action")
        c, h = row["candidate"][i], row["local"][i]
        g = s["action"][i]
        strict = g if i < row["warm"] or s["flag"][i] or c == row["history"][i] else h
        require(strict == row["strict"][i], "additional comparison")
        if i < row["warm"]:
            continue
        label = ("before", "first", "between", "next", "last")[sum(i >= t for t in (a, a + 8, b, b + 8))]
        parts = cell.setdefault("parts", {}).setdefault(label, Counter())
        parts.update(
            n=1,
            candidate=c == y,
            local=h == y,
            gate=g == y,
            native=action == y,
            knn48=row["knn48"][i] == y,
            strict=strict == y,
            both_wrong=c == h != y,
        )
        if i >= a:
            cell.setdefault("after", {}).setdefault(str(row["person"]), Counter()).update(
                n=1, gate=g == y, local=h == y
            )
        bins = cell.setdefault("disagreements", {})
        if c != h:
            code = "".join(map(str, (int(c == row["history"][i]), s["flag"][i], row["use"][i])))
            bins.setdefault(code, Counter()).update(n=1, shared=c == y, won=g == y != h, lost=h == y != g)


def intervals(report, groups, people, swapped):
    passed = {}
    for regime, names in (("return", ("reverse", "noisy")), ("permanent", ("stay", "stay_noise"))):
        ok = True
        for data in ("har", "motion"):
            cells = groups[data]["shared"]
            diffs = []
            for p in sorted(people[data]):
                left, right = (cells[w]["after"][str(p)] for w in names)
                require(left["n"] == right["n"], "mismatched denominators")
                diffs.append(
                    (left["gate"] - left["local"] + right["gate"] - right["local"]) / (2 * left["n"])
                )
            indices = np.random.default_rng(25122534 + int(swapped)).integers(
                len(diffs), size=(10000, len(diffs))
            )
            limits = np.quantile(np.array(diffs)[indices].mean(axis=1), (0.025, 0.975))
            estimate = report["estimates"][data][regime]
            np.testing.assert_allclose(
                [estimate["mean"], *estimate["ci95"]], [np.mean(diffs), *limits], atol=1e-12, rtol=0
            )
            require(estimate["passed"] is bool(limits[0] > 0), "interval conclusion")
            ok = ok and estimate["passed"]
        passed[regime] = ok
    return passed


def verify(folder, har, motion):
    path = folder / "events.jsonl"
    result = json.loads((folder / "return.json").read_bytes())
    require(
        result["protocol"] == LOCK == sha(ROOT / "research/RETURN_PROTOCOL.md")
        and result["trace"] == sha(path)
        and result["har"] == sha(har) == har_eval.SHA
        and result["motion"] == sha(motion) == pocket_eval.SHA,
        "hash",
    )
    models, _, _ = fixture()
    n = ticks = 0
    passes = []
    with path.open() as f:
        for swapped, people in ((False, PEOPLE), (True, SWAPPED)):
            banks = inputs.banks(har, motion, swapped)
            groups = {}
            for data, number, length, warm in (("motion", 1, 144, 24), ("har", 2, 88, 16)):
                group = groups.setdefault(data, {"shared": {}})["shared"]
                bank = banks[data]
                for idx, p in enumerate(people[data]):
                    for rep in range(32):

                        def rng(j, seed=(25122524 + int(swapped), number, p, rep)):
                            return np.random.default_rng([*seed, j])

                        cuts = rng(1)
                        a, b = (
                            (int(cuts.integers(32, 56)), int(cuts.integers(88, 113)))
                            if data == "motion"
                            else (int(cuts.integers(21, 35)), int(cuts.integers(53, 71)))
                        )
                        rows = {kind: json.loads(next(f)) for kind in WORLDS}
                        fixed = rows["fixed"]
                        source = inputs.prepare(
                            dict(fixed, histories={"shared": {"vote": fixed["vote"]}}), rng(0), bank
                        )
                        x = bank[p][0][fixed["pick"]]
                        neighbor = history_neighbors(x, warm)
                        for name, y, z, changes in independent(
                            a, b, fixed["truth"], rng(2).uniform(size=length) < 0.10, source[-1]
                        ):
                            r = rows[name]
                            require(
                                (data, p, rep, swapped, name, warm, length, [a, b], changes, y, z)
                                == (
                                    r["data"],
                                    r["person"],
                                    r["repeat"],
                                    r["swapped"],
                                    r["world"],
                                    r["warm"],
                                    len(r["truth"]),
                                    r["cuts"],
                                    r["changes"],
                                    r["truth"],
                                    r["reported"],
                                ),
                                "order or worlds",
                            )
                            require(
                                r["vote"] == fixed["vote"]
                                and r["pick"] == fixed["pick"]
                                and len(r["native"]) == len(r["strict"]) == length,
                                "pair",
                            )
                            inputs.verify_votes(r, source)
                            replay(r, neighbor, {})
                            cell = group.setdefault(name, {})
                            grade(r, cell, fixed)
                            totals(r, models[idx % 20], x, cell)
                            n += 1
                            ticks += length
                        for left, right in (
                            ("reverse", "stay"),
                            ("noisy", "stay_noise"),
                            ("partial", "stay_partial"),
                        ):
                            matched(rows[left], rows[right], b + 1)
                        matched(fixed, rows["masked"], length)
                print("Verified", data, swapped, n, flush=True)
            split = result["splits"]["swapped" if swapped else "primary"]
            require(split["groups"] == groups, "wrong scores")
            verify_tests(split, groups, qualified=swapped, seed=25122524, repeats=32)
            passes.append(intervals(split, groups, people, swapped))
        require(
            not f.read() and n == result["streams"] == 13824 and ticks == result["ticks"] == 1560576,
            "coverage",
        )
    joint = {k: all(t[k] for t in passes) for k in passes[0]}
    require(result["conditions"] == joint and result["passed"] is all(joint.values()), "conclusion")
    print("Verified 13,824 native trajectories and matched histories", joint)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("har", type=Path)
    cli.add_argument("motion", type=Path)
    args = cli.parse_args()
    verify(args.folder, args.har, args.motion)
