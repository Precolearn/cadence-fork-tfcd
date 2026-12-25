"""Test withdrawal limited to the shared predictions supported by a personal reference."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import har_eval
import numpy as np
import pocket_eval
from fault_eval import demand, save
from reference_eval import disjoint, samples
from reference_policy import Pair, Recent
from validity_eval import har_bank, motion_bank
from validity_scores import compare, delays, within

from tfcd.artifacts import digest, fixture

PROTOCOL = Path(__file__).resolve().parents[1] / "research/SCOPE_PROTOCOL.md"
PLAN = "bb3bf32070d56fb92d499d9cc351309ee2b03ce768face53bce7b3e82c7f0696"
SEED = 25122520
REPEATS = 32


@dataclass(frozen=True, slots=True)
class Decision:
    pair: Pair
    supported: bool
    alarm: bool

    @property
    def use_shared(self):
        return self.pair.use_shared and not (self.supported and self.alarm)

    @property
    def action(self):
        return self.pair.shared if self.use_shared else self.pair.local


class Limited:
    """The input to the reference is frozen at warm-up. Only settled, supported votes change risk."""

    def __init__(self):
        self.recent = Recent()
        self.risk = 0
        self.alarm = False
        self.pending = None

    def decide(self, tick, shared, local, reference):
        if reference is not None and (type(reference) is not int or reference not in (0, 1)):
            raise ValueError("invalid reference vote")
        pair = self.recent.decide(tick, shared, local)
        self.pending = Decision(pair, shared is not None and shared == reference, self.alarm)
        return self.pending

    def settle(self, issued, success):
        if self.pending is None or self.pending is not issued:
            raise ValueError("unmatched outcome")
        if success is not None and type(success) is not bool:
            raise ValueError("invalid outcome")
        answer = None if success is None else issued.action ^ int(not success)
        pair = issued.pair
        self.recent.settle(pair, None if answer is None else pair.action == answer)
        if answer is not None and issued.supported:
            self.risk = max(0, self.risk + (1 if pair.shared != answer else -1))
            if self.alarm:
                self.risk = min(2, self.risk)
                if not self.risk:
                    self.alarm = False
            elif self.risk >= 3:
                self.alarm = True
                self.risk = 2
        self.pending = None


def simulate(shared, local, forced, personal, warm, reported):
    policy = Limited()
    result = {k: [] for k in ("action", "use", "support", "flag", "risk", "global")}
    for i, (c, h, f, p, z) in enumerate(zip(shared, local, forced, personal, reported, strict=True)):
        d = policy.decide(i, None if f else c, h, None if i < warm else p)
        result["action"].append(d.action)
        result["use"].append(int(d.use_shared))
        result["support"].append(int(d.supported))
        result["flag"].append(int(d.alarm))
        result["risk"].append(policy.risk)
        result["global"].append(h if d.alarm else d.pair.action)
        if z is not None and (type(z) is not int or z not in (0, 1)):
            raise ValueError("binary feedback required")
        policy.settle(d, None if z is None else d.action == z)
    return result


def score(row, cell, fixed):
    y = np.asarray(row["truth"])
    t = np.arange(len(y))
    after = t >= row["warm"]
    s = row["scoped"]
    masks = {
        "all": after,
        "onset8": np.zeros(len(t), bool),
        "return8": np.zeros(len(t), bool),
    }
    for key, cut in zip(("onset8", "return8"), row["changes"], strict=False):
        masks[key][cut : cut + 8] = True
    hits = {k: np.asarray(row[k]) == y for k in ("candidate", "local", "recent", "knn48")}
    hits.update(
        gate=np.asarray(s["action"]) == y,
        plain=np.asarray(row["gate"]) == y,
        rollback=np.asarray(s["global"]) == y,
    )
    for label, mask in masks.items():
        cell.setdefault(label, Counter()).update(
            n=int(mask.sum()), **{k: int(v[mask].sum()) for k, v in hits.items()}
        )
    if row["world"] in ("fixed", "reverse", "noisy"):
        cell.setdefault("by_person", {}).setdefault(str(row["person"]), Counter()).update(
            n=int(after.sum()), **{k: int(v[after].sum()) for k, v in hits.items()}
        )
    support = np.asarray(s["support"], bool)
    alarm = np.asarray(s["flag"], bool)
    gate, plain, global_hits = hits["gate"], hits["plain"], hits["rollback"]
    changed = y != np.asarray(fixed["truth"])
    fields = dict(
        support=support,
        supported_right=support & hits["candidate"],
        other_right=~support & hits["candidate"],
        alarm=alarm,
        used=np.asarray(s["use"], bool),
        shared_and_local_wrong=~hits["candidate"] & ~hits["local"],
        rescued=gate & ~plain,
        lost=~gate & plain,
        rescued_vs_global=gate & ~global_hits,
        lost_vs_global=~gate & global_hits,
        changed=changed,
        blocked=(np.asarray(row["use"]) != np.asarray(s["use"])),
    )
    cell.setdefault("events", Counter()).update(
        count=1, no_change=int(not changed.any()), **{k: int(v[after].sum()) for k, v in fields.items()}
    )
    delays(cell, row, "detect", alarm, 1, 0)
    delays(cell, row, "clear", alarm, 0, 1)


def summarize(groups, swapped):
    comparison = compare(groups, qualified=swapped, seed=SEED)
    gains = {}
    for name, part in groups.items():
        worlds = part["shared"]
        gains[name] = sum(
            worlds[w]["all"]["gate"] - worlds[w]["all"]["plain"] for w in ("reverse", "noisy")
        )
    sparse = groups["sparse"]["shared"]
    fixed = sparse["fixed"]
    reverse = sparse["reverse"]
    extra = dict(
        false_fraction=fixed["events"]["alarm"] / fixed["all"]["n"],
        detect8=within(reverse["detect"]),
        clear8=within(reverse["clear"]),
    )
    return dict(
        groups=groups,
        **comparison,
        sparse=extra,
        net=gains,
        passed=comparison["eligible"] and min(gains["har"], gains["motion"]) >= 0,
    )


def evaluate(har, motion, out):
    demand(digest(PROTOCOL) == PLAN, "plan")
    models, _, _ = fixture()
    out.mkdir(parents=True, exist_ok=False)
    events = out / "events.jsonl"
    streams = ticks = 0
    splits = {}
    with events.open("x", encoding="ascii", newline="\n") as f:
        for swapped in (False, True):
            banks = dict(
                motion=motion_bank(motion, swapped=swapped), har=har_bank(har, swapped=swapped)[0]
            )
            disjoint(har, swapped)
            groups = {}
            for data, thin in (("motion", False), ("har", False), ("har", True)):
                key = "sparse" if thin else data
                worlds = groups.setdefault(key, {"shared": {}})["shared"]
                for row in samples(
                    data,
                    banks[data],
                    models,
                    swapped,
                    thin,
                    base_seed=SEED,
                    repeats=REPEATS,
                    outside=True,
                ):
                    row.update(swapped=swapped, thin=thin)
                    row["scoped"] = s = simulate(
                        row["vote"],
                        row["local"],
                        row["forced"],
                        row["history"],
                        row["warm"],
                        row["reported"],
                    )
                    label = row["world"]
                    if label == "fixed":
                        fixed = row
                    elif label in ("masked", "outside"):
                        demand(s["flag"] == fixed["scoped"]["flag"], "matched alarms")
                        if label == "masked":
                            demand(s == fixed["scoped"], "hidden labels leaked")
                    score(row, worlds.setdefault(label, {}), fixed)
                    streams += 1
                    ticks += len(row["truth"])
                    print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=f)
                print(key, swapped, streams, flush=True)
            splits["swapped" if swapped else "primary"] = summarize(groups, swapped)
    demand(digest(PROTOCOL) == PLAN, "plan changed")
    result = dict(
        protocol=PLAN,
        har=har_eval.SHA,
        motion=pocket_eval.SHA,
        trace=digest(events),
        streams=streams,
        ticks=ticks,
        splits=splits,
        passed=all(x["passed"] for x in splits.values()),
    )
    save(out / "scope.json", result)
    print("Limited withdrawal", result["passed"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("motion", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    evaluate(args.har, args.motion, args.out)
