"""Rebuild both branches and the restricted fallback on each trial from raw participant windows."""

import argparse
import json
from collections import Counter
from pathlib import Path

import har_eval
import numpy as np
import pocket_eval
import validity_inputs as inputs
from check_reference import history_neighbors, replay, sparse_bank, world
from check_validity import PEOPLE, ROOT, SWAPPED, require, sha, times, verify_tests

PLAN = "bb3bf32070d56fb92d499d9cc351309ee2b03ce768face53bce7b3e82c7f0696"
WORLDS = ("fixed", "reverse", "outside", "noisy", "partial", "masked", "random", "late", "brief")
COLUMNS = ("n", "local", "candidate", "gate", "recent", "knn48", "plain", "rollback")


def grade(row, cell, fixed):
    s = row["scoped"]
    length = len(row["truth"])
    require(
        set(s) == {"risk", "flag", "use", "support", "action", "global"}
        and all(
            len(values) == length
            and all(type(x) is int and 0 <= x <= (2 if name == "risk" else 1) for x in values)
            for name, values in s.items()
        ),
        "invalid encoding",
    )
    if row["world"] in ("outside", "masked"):
        require(s["flag"] == fixed["scoped"]["flag"], "warning without evidence")
        if row["world"] == "masked":
            require(s == fixed["scoped"], "hidden answer leak")
    for name in ("all", "onset8", "return8"):
        cell.setdefault(name, Counter(dict.fromkeys(COLUMNS, 0)))
    events = cell.setdefault("events", Counter())
    events.update(count=1, no_change=int(row["truth"] == fixed["truth"]))
    # Five-state transition table. The first three states are quiet, the last two carry the alarm.
    state = 0
    for i, y in enumerate(row["truth"]):
        awake = state >= 3
        prior = (0, 1, 2, 2, 1)[state]
        c, h = row["candidate"][i], row["local"][i]
        match = i >= row["warm"] and not row["forced"][i] and c == row["history"][i]
        normal = row["use"][i]
        active = normal and not (match and awake)
        action = c if active else h
        global_vote = h if awake else row["gate"][i]
        require(
            (prior, awake, match, active, action, global_vote)
            == tuple(s[k][i] for k in ("risk", "flag", "support", "use", "action", "global")),
            f"transition {i}",
        )
        if match:
            state = ((0, 0, 1, 4, 0) if c == row["reported"][i] else (1, 2, 3, 3, 3))[state]
        if i < row["warm"]:
            continue
        correct = action == y
        plain = row["gate"][i] == y
        fields = dict(
            n=1,
            local=h == y,
            candidate=c == y,
            gate=correct,
            recent=row["recent"][i] == y,
            knn48=row["knn48"][i] == y,
            plain=plain,
            rollback=global_vote == y,
        )
        cell["all"].update(fields)
        for k, t in zip(("onset8", "return8"), row["changes"], strict=False):
            if t <= i < t + 8:
                cell[k].update(fields)
        if row["world"] in ("fixed", "reverse", "noisy"):
            cell.setdefault("by_person", {}).setdefault(str(row["person"]), Counter()).update(fields)
        events.update(
            support=match,
            supported_right=match and c == y,
            other_right=not match and c == y,
            alarm=awake,
            used=int(active),
            shared_and_local_wrong=c == h != y,
            rescued=correct and not plain,
            lost=plain and not correct,
            rescued_vs_global=correct and global_vote != y,
            lost_vs_global=not correct and global_vote == y,
            changed=y != fixed["truth"][i],
            blocked=active != normal,
        )
    times(cell, row["changes"], s["flag"], ("detect", "clear"), 1)


def verify_stats(split, groups, swapped, people):
    require(split["groups"] == groups, "wrong counts")
    verify_tests(split, groups, qualified=swapped, seed=25122520, repeats=32)
    net = {}
    for k, g in groups.items():
        net[k] = sum(
            g["shared"][w]["events"]["rescued"] - g["shared"][w]["events"]["lost"]
            for w in ("noisy", "reverse")
        )
    thin = groups["sparse"]["shared"]
    reverse = thin["reverse"]
    periods = len(people["har"]) * 32
    up, down = [sum(reverse[w][str(i)] for i in range(1, 9)) / periods for w in ("detect", "clear")]
    fixed = thin["fixed"]
    expected = dict(false_fraction=fixed["events"]["alarm"] / fixed["all"]["n"], detect8=up, clear8=down)
    require(split["net"] == net and split["sparse"] == expected, "sensitivity")
    ok = split["eligible"] and net["har"] >= 0 and net["motion"] >= 0
    require(split["passed"] is ok, "limited test")
    return ok


def verify(folder, har, motion):
    path = folder / "events.jsonl"
    result = json.loads((folder / "scope.json").read_bytes())
    require(
        result["protocol"] == PLAN == sha(ROOT / "research/SCOPE_PROTOCOL.md")
        and sha(path) == result["trace"]
        and result["har"] == sha(har) == har_eval.SHA
        and result["motion"] == sha(motion) == pocket_eval.SHA,
        "hash",
    )
    n = ticks = 0
    passed = True
    with path.open() as f:
        for swapped, people in ((False, PEOPLE), (True, SWAPPED)):
            banks = inputs.banks(har, motion, swapped)
            banks["sparse"] = sparse_bank(har, swapped, banks["har"])
            groups = {}
            for label, length, warm in (("motion", 144, 24), ("har", 88, 16), ("sparse", 40, 12)):
                data = "motion" if length == 144 else "har"
                seed = 25122520 + int(swapped) + 2 * int(label == "sparse")
                bank = banks[label]
                require(set(bank) == set(people[data]), "participants")
                cells = groups.setdefault(label, {"shared": {}})["shared"]
                for person in people[data]:
                    for rep in range(32):

                        def rng(j, code=(seed, 2 if data == "har" else 1, person, rep)):
                            return np.random.default_rng([*code, j])

                        for name in WORLDS:
                            row = json.loads(next(f))
                            n += 1
                            ticks += length
                            require(
                                (
                                    row["data"],
                                    row["person"],
                                    row["repeat"],
                                    row["world"],
                                    row["warm"],
                                    len(row["truth"]),
                                    row["swapped"],
                                    row["thin"],
                                )
                                == (data, person, rep, name, warm, length, swapped, label == "sparse"),
                                "ledger order",
                            )
                            if name == "fixed":
                                fixed = row
                                source = inputs.prepare(
                                    dict(row, histories={"shared": {"vote": row["vote"]}}), rng(0), bank
                                )
                                neighbors = history_neighbors(bank[person][0][row["pick"]], warm)
                            partial = inputs.verify_votes(row, source)
                            if name == "outside":
                                conflict = np.not_equal(fixed["vote"], fixed["history"])
                                world(dict(row, world="partial"), fixed, rng, conflict)
                            else:
                                world(row, fixed, rng, partial)
                            replay(row, neighbors, {})
                            grade(row, cells.setdefault(name, {}), fixed)
            passed &= verify_stats(
                result["splits"]["swapped" if swapped else "primary"], groups, swapped, people
            )
        require(
            not f.read() and result["streams"] == n == 24192 and result["ticks"] == ticks == 2101248,
            "coverage",
        )
    require(passed is result["passed"], "overall")
    print("Validated all", n, "restricted withdrawal streams", passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("motion", type=Path)
    args = p.parse_args()
    verify(args.folder, args.har, args.motion)
