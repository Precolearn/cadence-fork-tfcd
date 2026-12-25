"""Match the actual observations, delays and answers given to different learners."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import hard_eval as hard
from applicability_models import Neighbors
from capacity_build import LAYOUTS, compile_variant
from capacity_eval import cycle_times
from capacity_eval import pack as data_for
from confirmed_eval import Confirmed, audit
from context_lock_eval import ROOT
from fault_eval import demand, save
from learning_eval import SWITCHES
from quorum_eval import draw, pack
from quorum_scores import unpack

from tfcd.artifacts import digest, fixture

PROTOCOL = ROOT / "research/PAIRED_PROTOCOL.md"
PLAN = "61af489e29d70426866ef9aa85961e718e439cd4e5ce5f21f775a38385cf368c"
CONTROL = ROOT / "research/evidence/capacity.json"
FULL = "624bc56ed3d30d7a4d73b39c1a698302758a7b805d8b105514330e9ff6eb7349"
MAIN = "fast64"
SEED = 25122514
HAR = ("native", "dual64", MAIN, "knn48")


class DelayedNeighbors(Neighbors):
    def __init__(self, limit):
        super().__init__(limit)
        self.accepted = 0

    def act(self, x):
        return self.predict(x)

    def accept(self, x, issued, success):
        self.learn(x, issued, success)
        self.accepted += 1

    def freeze(self, hold):
        return pack([self.predict(point) for point in hold])


def donated(row):
    return unpack(row, "queries"), unpack(row, "actions") ^ ~unpack(row, "judgments")


def matched(x, hold, donor, k):
    queries, bits = donated(donor)
    state = DelayedNeighbors(k)
    answers = []
    for t, point in enumerate(x):
        answers.append(state.act(point))
        j = t - 4
        if j >= 0 and queries[j]:
            state.accept(x[j], answers[j], answers[j] == int(bits[j]))
    demand(state.accepted == donor["accepted"], "missing labels")
    return dict(actions=pack(answers), hold=state.freeze(hold))


def block(args):
    return compare(args, *draw(SEED, args[3], args[4]))


def compare(args, plan, u, *, founders=LAYOUTS, paired=True, burst=16, school=HAR):
    folder, track, world, rep, i, model, data = args
    x, y, q, _ = data
    real = track != "founders"
    logs = []
    donor = None
    for name in school if real else founders:
        for own in (True, False) if paired and name not in ("native", "knn48") else (True,):
            lib = folder / name / "target/release/libtfcd_s1.so"
            agent = DelayedNeighbors(48) if name == "knn48" else Confirmed(model, lib)
            row = audit(agent, x, y, q, plan, u, "lag4", locked=None if own else donor, burst=burst)
            if name == "native":
                donor = donated(row)
            if real:
                for k in (48, 64):
                    row[f"k{k}"] = matched(x, q, row, k)
            logs.append(
                dict(track=track, world=world, rep=rep, i=i, variant=name, own=own, case="lag4", **row)
            )
    return logs


def tasks(folder, har):
    models, raw, original = fixture()
    tr, a, _, te, b, _ = hard.load_har(har)
    banks = dict(real=hard.real_bank(tr, a, te, b))
    for track in ("founders", "real", "repeat"):
        for world, _ in hard.WORLDS:
            if track == "founders" and world == "fixed":
                continue
            packets = [data_for(track, world, i, banks, raw, original) for i in range(20)]
            for rep in range(21 if track == "founders" else 3):
                for i, model in enumerate(models):
                    yield folder, track, world, rep, i, model, packets[i]


def count(row, labels, target, name, s):
    good = unpack(row, "actions") == labels
    s[name + "correct"] += int(good[60:].sum())
    s[name + "hold"] += int((unpack(row, "hold") == target).sum())
    if s["changes"]:
        s[name + "early"] += sum(int(good[t : t + 20].sum()) for t in SWITCHES)
    return good


def tally(cells, row, data):
    track, world, v = row["track"], row["world"], row["variant"]
    key = "/".join([track, world, v, "own" if row["own"] else "matched"])
    if key not in cells:
        cells[key] = dict(schedules=[], slowest=0, oldest=0)
    cell = cells[key]
    if row["i"] == 0:
        cell["schedules"].append(Counter())
    s = cell["schedules"][row["rep"]]
    s["changes"] += 4 if world == "reversing" else 0
    _, y, _, target = data
    good = count(row, y, target, "", s)
    checked = unpack(row, "queries")
    s.update(
        queries=int(checked.sum()),
        accepted=row["accepted"],
        votes=row["votes"],
        wrong=int((checked & (good != unpack(row, "judgments"))).sum()),
    )
    for mode in ("honest", "blind", "aware"):
        s[mode] += int((unpack(row, mode) != good).sum())
    cell["oldest"] = max(cell["oldest"], row["oldest"])
    if track == "founders":
        lags = cycle_times(unpack(row, "actions"), y)
        cell["slowest"] = max([cell["slowest"], *(n or 0 for n in lags)])
        s.update(recovered=sum(t is not None and t <= 42 for t in lags), missed=lags.count(None))
    else:
        for model in ("k48", "k64"):
            count(row[model], y, target, model + "_", s)


def outcome(cells, full, primary, *, limit_cost=False):
    checks = {}
    for key, c in cells.items():
        track, world, name, budget = key.split("/")
        label = track + "/" + world
        ds = c["schedules"]
        c["totals"] = total = {k: sum(d[k] for d in ds) for k in ds[0]}
        regular = full[label]["totals"][name]["holdout"]
        c["worst_drop"] = regular - min(d["hold"] for d in ds)
        if name != primary or budget != "own":
            continue
        checks[label + "/hold"] = c["worst_drop"] <= 408
        if limit_cost:
            checks[label + "/cost"] = 2 * total["queries"] <= len(ds) * 20 * 680
        if track == "founders":
            checks["first"] = ds[0]["recovered"] == 80
            checks["others"] = total["recovered"] - ds[0]["recovered"] == 1600
        else:
            peer = cells[label + "/knn48/own"]["schedules"]
            checks[label + "/matched48"] = total["correct"] >= total["k48_correct"]
            checks[label + "/own48"] = total["correct"] >= sum(d["correct"] for d in peer)
    return checks


def result(cells):
    full = json.loads(CONTROL.read_bytes())["cells"]
    checks = outcome(cells, full, MAIN)
    demand(len(cells) == 39 and len(checks) == 15, "incomplete comparisons")
    return dict(cells=cells, checks=checks, passed=all(checks.values()))


def evaluate(har, folder, workers):
    demand(digest(PROTOCOL) == PLAN and digest(CONTROL) == FULL, "changed protocol or baseline")
    folder.mkdir(parents=True, exist_ok=False)
    for name in LAYOUTS:
        compile_variant(folder, name)
    jobs = list(tasks(folder.resolve(), har))
    events = folder / "events.jsonl"
    cells = {}
    n = 0
    with (
        ProcessPoolExecutor(max_workers=workers) as pool,
        events.open("x", encoding="ascii", newline="\n") as f,
    ):
        for job, group in zip(jobs, pool.map(block, jobs), strict=True):
            for row in group:
                tally(cells, row, job[-1])
                n += 1
                print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=f)
            if job[4] == 19:
                print(*job[1:4], n, flush=True)
    demand(n == 7740 and digest(PROTOCOL) == PLAN, "ledger length or lock changed")
    report = result(cells)
    save(
        folder / "paired.json",
        dict(protocol=PLAN, baseline=FULL, har=digest(har), trace=digest(events), streams=n, **report),
    )
    print("Paired eligibility", report["checks"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    evaluate(args.har, args.folder, args.workers)
