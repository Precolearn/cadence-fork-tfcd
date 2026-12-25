"""Recalculate audit schedules after choosing between a frozen donor and live personal retrieval."""

import argparse
import json
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from confirmed_eval import audit
from disjoint_eval import tasks
from fault_eval import demand, save
from paired_eval import DelayedNeighbors, donated
from quorum_eval import pack
from quorum_scores import unpack
from validity_eval import ROOT

from tfcd.artifacts import digest

PLAN = "d19e0cf4c8909b0ee62de697f3135034b8d303875c82f08ebf0d086e9da907d8"
PROTOCOL = ROOT / "research/HANDOVER_PROTOCOL.md"
SOURCE = "bb05ef986eda2a6c29334044f492df2a09660516cf70cfe05ea827e16e399af7"
REFERENCE = ROOT / "research/evidence/disjoint.json"
MODES = ("local", "shared", "recent", "settled", "window", "paired")
SEED = 25122601
QUOTA = "dafaf61f299ec2621a8dce004aa6f69656a6b1847ce0a6907f94a3225e2e3589"


class Comparison:
    """The donor vote is read at the current index only. All six arms start empty."""

    def __init__(self, mode, shared):
        demand(mode in MODES, "method")
        self.mode = mode
        self.shared = shared
        self.memory = DelayedNeighbors(64)
        self.recent = deque(maxlen=3)
        self.reliable = deque(maxlen=8)
        self.local = []
        self.pending = []

    @property
    def accepted(self):
        return self.memory.accepted

    def act(self, point):
        t = len(self.local)
        h = self.memory.act(point)
        c = int(self.shared[t])
        # A disputed but unsettled answer counts against a guaranteed historical lead.
        use = {
            "local": False,
            "shared": True,
            "recent": sum(self.recent) > 0,
            "settled": sum(self.reliable) > 2,
            "window": sum(self.pending[-11:]) > 2,
            "paired": sum(self.recent) > 0,
        }[self.mode]
        self.local.append(h)
        self.pending.append(-int(h != c))
        return c if use else h

    def accept(self, point, issued, success):
        source = len(self.local) - 5
        demand(source >= 0, "early verdict")
        h = self.local[source]
        label = int(issued) ^ int(not success)
        correct = h == label
        self.memory.accept(point, h, correct)
        gain = int(self.shared[source] == label) - int(correct)
        self.pending[source] = gain
        self.recent.append(gain)
        self.reliable.append(gain)

    def freeze(self, hold):
        demand(not hold, "no subsequent readout")
        return pack(self.local)


def fixed_schedule(phase):
    demand(0 <= phase < 616, "phase")
    ticks = np.arange(617)
    paid = (ticks * 276 + phase) // 616
    plan = set(range(64)) | set((64 + np.flatnonzero(np.diff(paid))).tolist())
    demand(len(plan) == 340, "wrong number of questions")
    return plan


def run(job, *, quota=False):
    side, prior, current, rep, i, x, y, _, c = job
    seed = [SEED + int(quota), rep, i]
    phase = int(np.random.default_rng([*seed, 1]).integers(616 if quota else 4))
    plan = fixed_schedule(phase) if quota else set(range(64)) | set(range(phase, 680, 4))
    faults = np.random.default_rng([*seed, 2]).random((680, 5))
    out = []
    for mode in MODES[:-1] if quota else MODES:
        policy = Comparison(mode, c)
        pair = donated(out[0]) if mode == "paired" else None
        row = audit(policy, x, y, (), plan, faults, "lag4", locked=pair, burst=0 if quota else 2)
        row["local"] = row.pop("hold")
        out.append(
            dict(side=side, prior=prior, current=current, rep=rep, i=i, method=mode, case="lag4", **row)
        )
    if quota:
        mask, first = donated(out[0])
        for r in out:
            asked, labels = donated(r)
            demand(
                np.array_equal(asked, mask)
                and np.array_equal(first[mask], labels[mask])
                and r["local"] == out[0]["local"]
                and r["votes"] == out[0]["votes"],
                "action-dependent evidence",
            )
    return out


def sessions(har, donor):
    votes = {}
    with donor.open(encoding="ascii") as f:
        for line in f:
            r = json.loads(line)
            if r["variant"] == "dual64":
                votes[1 - r["side"], r["world"], r["rep"], r["i"]] = unpack(r, "hold")
    demand(len(votes) == 240, "donors")
    for _, side, world, rep, i, _, x, y, _, _, people, _ in tasks(None, har):
        for past in ("fixed", "reversing"):
            yield side, past, world, rep, i, x, y, people, votes[side, past, rep, i]


def tally(cell, records, job):
    _, _, world, _, _, _, y, people, _ = job
    reference = unpack(records[0], "actions")
    original = unpack(records[0], "queries")
    for row in records:
        detail = cell.setdefault(row["method"], {})
        action = unpack(row, "actions")
        local = unpack(row, "local")
        queries = unpack(row, "queries")
        correct = action == y
        used = (action != local)[60:]
        after = correct[60:]
        reliable = (local == y)[60:]
        without = (reference == y)[60:]
        if row["method"] == "paired":
            demand(
                np.array_equal(local, reference) and np.array_equal(queries, original), "fixed audit path"
            )
        flags = dict(
            warm=int(correct[:60].sum()),
            correct=int(after.sum()),
            uses=int(used.sum()),
            wins=int((used & after).sum()),
            gain=int(after.sum() - reliable.sum()),
            path=int(reliable.sum() - without.sum()),
            different=int((reference[60:] != local[60:]).sum()),
            queries=int(queries.sum()),
            changed_queries=int((queries != original).sum()),
            votes=row["votes"],
        )
        if world == "reversing":
            flags.update(
                on=int(correct[160:180].sum() + correct[420:440].sum()),
                back=int(correct[300:320].sum() + correct[560:580].sum()),
            )
        detail.setdefault("total", Counter()).update(flags)
        for p in set(people):
            keep = people[60:] == p
            detail.setdefault("people", {}).setdefault(str(p), Counter()).update(
                n=int(keep.sum()), hits=int(after[keep].sum())
            )


def summarize(group, world):
    recent = group["recent"]
    tests = {}
    for name in ("local", "shared"):
        diff = []
        for p, row in sorted(recent["people"].items(), key=lambda item: int(item[0])):
            other = group[name]["people"][p]
            demand(other["n"] == row["n"] and row["n"] > 0, "people")
            diff.append((row["hits"] - other["hits"]) / row["n"])
        demand(len(diff) == 15, "coverage")
        draws = np.random.default_rng(SEED + 1).choice(diff, (10000, len(diff)))
        ci = np.percentile(draws.mean(axis=1), [2.5, 97.5]).tolist()
        net = recent["total"]["correct"] - group[name]["total"]["correct"]
        tests[name] = dict(mean=float(np.mean(diff)), ci95=ci, net=net)
    q = recent["total"]
    demand(tests["local"]["net"] == q["gain"] + q["path"], "path decomposition")
    gates = dict(
        lead=tests["local"]["ci95"][0] > (0 if world == "reversing" else -0.02),
        retained=tests["shared"]["net"] >= 0,
        budget=q["queries"] <= 20400,
    )
    return dict(tests=tests, gates=gates, passed=all(gates.values()))


def evaluate(har, donor, folder, workers, *, quota=False):
    protocol = ROOT / "research/QUOTA_PROTOCOL.md" if quota else PROTOCOL
    lock = QUOTA if quota else PLAN
    demand(digest(protocol) == lock and digest(REFERENCE) == SOURCE, "design")
    original = json.loads(REFERENCE.read_bytes())
    demand(digest(donor) == original["trace"] and digest(har) == original["har"], "immutable inputs")
    folder.mkdir(parents=True, exist_ok=False)
    jobs = list(sessions(har, donor))
    events = folder / "events.jsonl"
    groups = {}
    n = 0
    with (
        events.open("x", encoding="ascii", newline="\n") as f,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for job, records in zip(jobs, pool.map(partial(run, quota=quota), jobs), strict=True):
            key = "/".join(map(str, job[:3]))
            tally(groups.setdefault(key, {}), records, job)
            for row in records:
                print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=f)
                n += 1
            if n % 240 == 0:
                print("Scheduled", n, flush=True)
    demand(n == (2400 if quota else 2880) and len(groups) == 8 and digest(protocol) == lock, "coverage")
    checks = {k: summarize(v, k.split("/")[-1]) for k, v in groups.items()}
    passed = all(v["passed"] for v in checks.values())
    save(
        folder / ("quota.json" if quota else "handover.json"),
        dict(
            protocol=lock,
            source=SOURCE,
            trace=digest(events),
            streams=n,
            groups=groups,
            checks=checks,
            passed=passed,
        ),
    )
    print("All transfer criteria met", passed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("har", "donor", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--quota", action="store_true")
    args = cli.parse_args()
    evaluate(args.har, args.donor, args.out, args.workers, quota=args.quota)
