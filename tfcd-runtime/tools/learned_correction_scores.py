"""Score frozen, adaptive and mismatched judgments, separately from closed-loop outcomes."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from learned_correction_book import ARMS, CAUSES, HORIZONS, LOCK, RECORD
from learned_correction_eval import PLAN, WORLDS, read

from tfcd.artifacts import digest

COLUMNS = [
    "gain",
    "changed",
    "helped",
    "harmed",
    "stream_min",
    "person_min",
    "stopped",
    "people_stopped",
    "blocked_stream",
    "blocked_person",
    "blocked_cap",
    "paid_hits",
]
SWAPS = "LFM"


def ledgers(folder, tape):
    meta = json.loads((folder / "decisions.json").read_bytes())
    lengths = meta["lengths"]
    demand(len(lengths) == 256 and all(type(x) is int and 0 <= x <= 184 for x in lengths), "lengths")
    size = len(RECORD)
    count = len(ARMS) * 256 * 184 * size + sum(lengths) * 13
    path = folder / "decisions.gz"
    with gzip.open(path, "rb") as f:
        raw = f.read(4 * count + 1)
    demand(
        len(raw) == 4 * count
        and meta
        == dict(
            schema="tfcd.learned-correction-decisions.v1",
            protocol=PLAN,
            tape=tape,
            fields=RECORD,
            reasons=list(CAUSES),
            arms=ARMS,
            horizons=list(HORIZONS),
            lengths=lengths,
            archive=digest(path),
            trace=hashlib.sha256(raw).hexdigest(),
        ),
        "sealed ledger",
    )
    data = np.frombuffer(raw, "<i4")
    traces = []
    forks = []
    i = 0
    for n in lengths:
        records = []
        for name in ARMS:
            records.append(data[i : i + 184 * size].reshape(184, size))
            i += 184 * size
            if name == "L":
                forks.append(data[i : i + 13 * n].reshape(n, 13))
                i += 13 * n
        traces.append(records)
    demand(i == count, "extra fields")
    return np.array(traces), forks, meta


def values(base, records):
    times = np.flatnonzero(base[:, 1])[64:]
    who = base[times, 0]
    local = base[times, 3]
    y = base[times, -1]
    route = records[:, :, -1]
    cause = records[:, :, -2]
    moves = route != local
    credit = (route == y).astype(int) - (local == y)
    individual = np.zeros((len(records), 31), int)
    least = individual.copy()
    for j, p in enumerate(who):
        individual[:, p] += credit[:, j]
        least[:, p] = np.minimum(least[:, p], individual[:, p])
    current = credit.cumsum(1)
    floor = np.minimum(current.min(1), 0)
    demand(np.array_equal(cause == 5, moves) and moves.sum(1).max() <= 32, "quota")
    demand(
        floor.min() >= -1
        and least.min() >= -1
        and (records[:, :, 8] >= -1).all()
        and ((records[:, :, 9] - records[:, :, 10]) >= -1).all(),
        "hard floor",
    )
    demand(
        (times == records[:, :, 0]).all()
        and (records[:, :, 1] == who).all()
        and (records[:, :, 2] == local).all()
        and (records[:, :, 5] == moves.cumsum(1) - moves).all(),
        "clock",
    )
    return np.stack(
        (
            credit.sum(1),
            moves.sum(1),
            (credit > 0).sum(1),
            (credit < 0).sum(1),
            floor,
            least.min(1),
            floor < 0,
            (least < 0).sum(1),
            (cause == 2).sum(1),
            (cause == 3).sum(1),
            (cause == 1).sum(1),
            (route == y).sum(1),
        ),
        axis=1,
    ), individual


def totals(a):
    t = a.sum(0)
    t[:, 4:6] = a[:, :, 4:6].min(0)
    return {name: row.tolist() for name, row in zip(ARMS, t, strict=True)}


def compare(data):
    delta = data[:, :, 0]
    counts = delta.reshape(64, 4, -1).sum(1)
    out = {}
    for k, arm in enumerate(ARMS):
        g = counts[:, 1] - counts[:, k]
        out[arm] = [
            int(g.sum()),
            int((g > 0).sum()),
            int((g == 0).sum()),
            int((g < 0).sum()),
            int(g.min()),
        ]
    return out


def match(rows, logs, forks):
    parts = []
    for i, (base, events, control) in enumerate(zip(rows, logs[:, 1], forks, strict=True)):
        index = control[:, 0]
        demand(
            np.array_equal(index, np.flatnonzero((events[:, -2] >= 4) & (events[:, 11] > 0))),
            "recurrence",
        )
        t = events[index, 0]
        y = base[t, -1]
        good = events[index, 3] == y
        demand(np.array_equal(2 * good.astype(int) - 1, control[:, 8]), "current loss")
        demand(np.array_equal(events[index, 13:15], control[:, 2:4]), "unchanged estimate")
        parts.append(
            np.column_stack((np.repeat(i, len(index)), t, events[index, 4], good, control[:, 1:]))
        )
    return np.vstack(parts).astype("<i4")


def paired(z):
    y = z[:, 3].astype(bool)
    missed = z[:, 4] == 0
    out = {}
    for j, name in enumerate(SWAPS):
        num, den = z[:, 5 + 2 * j : 7 + 2 * j].T
        demand(((num > 0) & (den > num)).all(), "probability")
        prob = num / den
        use = 2 * num > den
        correct = use == y
        selected = use[:, None] * z[:, 11:]
        valid = z[:, 1, None] + np.array(HORIZONS) <= 680
        up = np.where(valid, selected, 0).sum(0)
        rest = np.where(valid, selected - selected[:, :1], 0).sum(0)
        bins = []
        for b in range(10):
            mask = (10 * num // den) == b
            if mask.any():
                bins.append([b, int(mask.sum()), int(y[mask].sum()), round(float(prob[mask].mean()), 9)])
        out[name] = dict(
            correct=int(correct.sum()),
            regret=int((~correct).sum()),
            changed=int(use.sum()),
            repeated=int((missed & use & ~y).sum()),
            false_alarm=int((use & ~y).sum()),
            missed=int((~use & y).sum()),
            brier=round(float(np.mean((prob - y) ** 2)), 9),
            log_loss=round(float(np.mean(np.where(y, -np.log(prob), -np.log1p(-prob)))), 9),
            bins=bins,
            net=up.tolist(),
            after=rest.tolist(),
        )
    return dict(
        n=len(z),
        valid=valid.sum(0).tolist(),
        previous_failed=int(missed.sum()),
        correctable=int(y.sum()),
        swap=out,
        events=hashlib.sha256(z.tobytes()).hexdigest(),
    )


def criteria(all_arms, world, phases, people, compared):
    scores = compared["swap"]
    u = scores["L"]
    rivals = [scores[t] for t in "FM"]
    return dict(
        calibration=all(u["brier"] < p["brier"] and u["log_loss"] < p["log_loss"] for p in rivals),
        choice=all(u["correct"] > p["correct"] for p in rivals),
        fork=all(u["net"][3] > p["net"][3] for p in rivals),
        full=all(all_arms["L"][0] > all_arms[k][0] for k in "KFMRUG"),
        activity=all(all_arms["L"][1] >= all_arms[k][1] for k in "FM"),
        worlds=all(v["L"][0] >= 0 for v in world.values()),
        phases=min(phases) >= 0,
        persons=min(people) >= 0,
    )


def score(folder, prior, book):
    demand(digest(prior) == LOCK, "prior")
    rows, _, tape = read(folder, prior)
    logs, branches, meta = ledgers(book, tape)
    stats, individuals = map(
        np.array, zip(*(values(row, r) for row, r in zip(rows, logs, strict=True)), strict=True)
    )
    all_arms = totals(stats)
    by_scene = {w: totals(stats[i::4]) for i, w in enumerate(WORLDS)}
    phase = [int(stats.reshape(64, 4, len(ARMS), -1)[i::4, :, 1, 0].sum()) for i in range(4)]
    ids = sorted(map(int, np.unique(rows[:, :, 0])))
    people = individuals[:, 1].sum(0)[ids].tolist()
    z = match(rows, logs, branches)
    compare_all = paired(z)
    scenes = {w: paired(z[z[:, 0] % 4 == j]) for j, w in enumerate(WORLDS)}
    flags = criteria(all_arms, by_scene, phase, people, compare_all)
    return dict(
        schema="tfcd.learned-correction.v1",
        ledger=meta,
        columns=COLUMNS,
        arms=all_arms,
        world=by_scene,
        people=ids,
        person=people,
        phase=phase,
        paired=compare(stats),
        repeat=compare_all,
        scenes=scenes,
        checks=flags,
        advance=all(flags.values()),
        paths=hashlib.sha256(stats.astype("<i4").tobytes()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "prior", "book", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder, args.prior, args.book))
