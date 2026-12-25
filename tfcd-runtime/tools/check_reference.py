"""Check raw sampling, sealed votes, alarms, counterfactual scores and paired tests independently."""

import argparse
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import har_eval
import numpy as np
import pocket_eval
import validity_inputs as inputs
from check_validity import PEOPLE, ROOT, SWAPPED, WORLDS, require, sha, times, verify_tests

METHODS = (
    "candidate",
    "local",
    "gate",
    "original",
    "knn48",
    "recent",
    "lag1",
    "lag2",
    "lag4",
    "lag5",
    "discount",
    "history",
    "inverted",
)
OBSERVABLES = (*METHODS, "forced", "vote", "alarm", "warning", "use")
PLAN = "b34ab533354883c9b23dfe684b29d6b070812d3247228696d182c182e83381dd"


def sparse_bank(path, swapped, bank):
    part = "train" if swapped else "test"
    with ZipFile(path) as outer, ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:
        x, y, _ = har_eval.load(z, part)
        with z.open(f"UCI HAR Dataset/{part}/subject_{part}.txt") as f:
            ps = np.loadtxt(f, dtype=int)
    result = {}
    for person, (features, labels, votes) in bank.items():
        points = x[(ps == person) & np.isin(y, [3, 4])]
        counts = [0, 0]
        selected = []
        left, right = set(), set()
        for i, label in enumerate(labels):
            counts[label] += 1
            if counts[label] % 2 == 0:
                continue
            a, b = np.split(points[i], 2)
            left.add(tuple(a.flat))
            right.add(tuple(b.flat))
            selected.append(i)
        require(min(counts) >= 39 and not left.intersection(right), "insufficient independent windows")
        result[person] = features[selected], labels[selected], votes[selected]
    return result


def world(row, fixed, gen, partial):
    w = row["world"]
    n = len(fixed["truth"])
    r = gen(1)
    (a, b), (c, d) = {144: ((32, 55), (88, 112)), 88: ((21, 34), (53, 70)), 40: ((14, 17), (26, 30))}[n]
    start, end = int(r.integers(a, b + 1)), int(r.integers(c, d + 1))
    y = np.array(fixed["truth"])
    truth = y.copy()
    cuts = []
    if w in ("reverse", "noisy", "masked", "partial"):
        cuts = [start, end]
        truth[start:end] ^= partial[start:end] if w == "partial" else 1
    elif w == "random":
        truth = gen(3).integers(2, size=n)
    elif w == "late":
        cuts = [start]
        truth[:start] = gen(3).integers(2, size=n)[:start]
    elif w == "brief":
        cuts = [start, start + 4]
        truth[start : start + 4] ^= 1
    seen = y if w == "masked" else truth
    if w == "noisy":
        seen = truth ^ (gen(2).random(n) < 0.1)
    require(
        row["truth"] == truth.tolist() and row["reported"] == seen.tolist() and row["changes"] == cuts,
        "world",
    )
    require(row["pick"] == fixed["pick"] and row["vote"] == fixed["vote"], "pairing")
    if w == "masked":
        require(all(row[k] == fixed[k] for k in OBSERVABLES), "truth leak")


def history_neighbors(x, warm):
    length = np.sqrt(np.sum(x**2, axis=1))
    return [
        int(np.argmax((x[:warm] @ v) / (length[:warm] * norm)))
        for v, norm in zip(x[warm:], length[warm:], strict=True)
    ]


def replay(row, neighbor, cell):
    n, warm = len(row["truth"]), row["warm"]
    require(
        all(
            len(row[k]) == n and all(type(v) is int and v in (0, 1) for v in row[k]) for k in OBSERVABLES
        ),
        "malformed votes",
    )
    risk = [0] * 3
    flags = [False] * 3
    gain = []
    discounted = 0.0
    cuts = row["changes"]
    stats = cell.setdefault("events", Counter())
    for k in ("all", "onset8", "return8"):
        cell.setdefault(k, Counter(dict.fromkeys(("n", *METHODS), 0)))
    for i, y in enumerate(row["truth"]):
        f = i < 2
        h = row["local"][i]
        c = h if f else row["vote"][i]
        z = row["reported"][i]
        ref = row["reported"][neighbor[i - warm]] if i >= warm else 0
        a, local_alarm, w = flags
        use = not f and sum(gain[-3:]) > 0
        g = c if use else h
        wins = sum(gain[-8:])
        votes = dict(
            forced=int(f),
            alarm=int(a),
            warning=int(w),
            history=ref,
            inverted=ref ^ int(w),
            use=int(use),
            gate=g,
            candidate=c,
            original=c if not a and (wins >= 2 or (local_alarm and wins > 0)) else h,
            recent=c if wins > 0 else h,
            discount=c if discounted > 0 else h,
        )
        for m in (1, 2, 4, 5):
            votes[f"lag{m}"] = c if sum(gain[-m:]) > 0 else h
        for key, expected in votes.items():
            require(row[key][i] == expected, f"step {i} {key} mismatch")
        if i >= warm:
            scored = {k: int(row[k][i] == y) for k in METHODS}
            cell["all"].update(n=1, **scored)
            for k, t in zip(("onset8", "return8"), cuts, strict=False):
                if 0 <= i - t < 8:
                    cell[k].update(n=1, **scored)
            if row["world"] in ("fixed", "reverse", "noisy"):
                p = cell.setdefault("by_person", {}).setdefault(str(row["person"]), Counter())
                p.update(n=1, candidate=c == y, gate=g == y, local=h == y, recent=scored["recent"])
            active = w and sum(t <= i for t in cuts) == 1
            stats.update(
                alarm=a,
                warning=w,
                shared=use,
                both_wrong=c == h != y,
                disagree=c != h,
                adopt=g != h,
                saved_vs_local=g == y != h,
                lost_vs_local=h == y != g,
                saved_vs_shared=g == y != c,
                lost_vs_shared=c == y != g,
                flagged_middle=active,
                shared_right_in_middle=active and c == y,
            )
        if not f:
            gain.append(int(c == z) - int(h == z))
            discounted = discounted * 7 / 8 + gain[-1]
        for j, pred in enumerate((c, h, ref)):
            if (j == 0 and f) or (j == 2 and i < warm):
                continue
            risk[j] = sorted([0, 4, risk[j] + (1 if pred != z else -1)])[1]
            if risk[j] in (0, 4):
                flags[j] = risk[j] == 4
    times(cell, cuts, row["alarm"], ("detect", "clear"), 1)
    times(cell, cuts, row["warning"], ("warn", "reset"), 1)


def verify_sensors(split, groups, people):
    results = {}
    for data, group in groups.items():
        fixed = group["shared"]["fixed"]
        reverse = group["shared"]["reverse"]
        n = 8 * len(people["har" if data == "sparse" else data])
        f = fixed["events"]["warning"] / fixed["all"]["n"]
        a, b = [
            sum(h.get(str(i), 0) for i in range(1, 9)) / n for h in (reverse["warn"], reverse["reset"])
        ]
        results[data] = {
            "false_fraction": f,
            "detect8": a,
            "clear8": b,
            "pass": f <= 0.02 and min(a, b) >= 0.9,
        }
    require(results == split["history_sensors"], "reference alert rates")
    return results["motion"]["pass"] and results["har"]["pass"]


def verify(folder, har, motion):
    events = folder / "events.jsonl"
    report = json.loads((folder / "reference.json").read_bytes())
    require(sha(ROOT / "research/REFERENCE_PROTOCOL.md") == report["protocol"] == PLAN, "plan")
    require(
        sha(events) == report["trace"]
        and sha(har) == report["har"] == har_eval.SHA
        and sha(motion) == report["motion"] == pocket_eval.SHA,
        "evidence hash",
    )
    streams = ticks = 0
    accuracy = history = shared = True
    with events.open(encoding="ascii") as f:
        for swapped, people in ((False, PEOPLE), (True, SWAPPED)):
            groups = {}
            banks = inputs.banks(har, motion, swapped)
            banks["sparse"] = sparse_bank(har, swapped, banks["har"])
            for key, length, warm in (("motion", 144, 24), ("har", 88, 16), ("sparse", 40, 12)):
                thin = key == "sparse"
                data = "har" if thin else key
                bank = banks[key]
                require(set(bank) == set(people[data]), "unexpected participants")
                worlds = groups.setdefault(key, {"shared": {}})["shared"]
                for person in people[data]:
                    for rep in range(8):

                        def gen(k, person=person, rep=rep, data=data, seed=25122504 + swapped + 2 * thin):
                            return np.random.default_rng(
                                [seed, 1 if data == "motion" else 2, person, rep, k]
                            )

                        for name in (*WORLDS, "late", "brief"):
                            row = json.loads(next(f))
                            streams += 1
                            ticks += length
                            require(
                                (
                                    row["swapped"],
                                    row["thin"],
                                    row["data"],
                                    row["person"],
                                    row["repeat"],
                                    row["world"],
                                    len(row["truth"]),
                                    row["warm"],
                                )
                                == (swapped, thin, data, person, rep, name, length, warm),
                                "ledger order",
                            )
                            if name == "fixed":
                                fixed = row
                                source = inputs.prepare(
                                    dict(row, histories={"shared": {"vote": row["vote"]}}), gen(0), bank
                                )
                                neighbors = history_neighbors(bank[person][0][row["pick"]], warm)
                            partial = inputs.verify_votes(row, source)
                            world(row, fixed, gen, partial)
                            replay(row, neighbors, worlds.setdefault(name, {}))
            split = report["splits"]["swapped" if swapped else "primary"]
            require(split["groups"] == groups, "reconstructed counts")
            verify_tests(split, groups, qualified=swapped, seed=25122504)
            history &= verify_sensors(split, groups, people)
            ok = all(r["pass"] for r in split["tests"])
            require(split["accuracy_pass"] is ok, "accuracy test")
            accuracy &= ok
            shared &= all(r["pass"] for r in split["sensors"].values())
        require(
            not f.read() and report["streams"] == streams and report["ticks"] == ticks,
            "incomplete ledger",
        )
    require(
        report["accuracy_pass"] is accuracy
        and report["history_pass"] is history
        and report["shared_pass"] is shared,
        "decision",
    )
    print(
        f"Verified {streams} streams and {ticks} ticks. Accuracy {accuracy}, history {history}, shared {shared}"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("har", type=Path)
    cli.add_argument("motion", type=Path)
    args = cli.parse_args()
    verify(args.folder, args.har, args.motion)
