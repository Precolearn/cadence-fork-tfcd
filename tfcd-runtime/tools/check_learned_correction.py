"""Verify each on-policy correction, same-state intervention and grouped score independently."""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from check_correction_clock import paid, replay
from check_validity import ROOT, require, sha

NAMES = "KLFMRBUG"
SCENES = ("fixed", "all", "one", "minor")
H = (1, 5, 20, 42, 100)


def average(values):
    return round(math.fsum(values) / len(values), 9)


def swaps(rows):
    observed = []
    counts = [0] * 5
    for x in rows:
        for i, h in enumerate(H):
            counts[i] += int(x[1] <= 680 - h)
        observed.append(x[3])
    estimates = {}
    for k, name in enumerate("LFM"):
        brier = []
        logs = []
        buckets = [[] for _ in range(10)]
        taken = loss = again = false = miss = 0
        gain = [0] * 5
        post = [0] * 5
        for row in rows:
            _, t, _, y, previous = row[:5]
            w, n = row[5 + 2 * k : 7 + 2 * k]
            p = w / n
            brier.append((p - y) ** 2)
            logs.append(-math.log(p if y else 1 - p))
            buckets[10 * w // n].append((p, y))
            if 2 * w <= n:
                miss += y
                loss += y
                continue
            taken += 1
            if not y:
                false += 1
                loss += 1
                again += 1 - previous
            for h, d in enumerate(H):
                if t + d <= 680:
                    gain[h] += row[11 + h]
                    post[h] += row[11 + h] - row[11]
        bins = [
            [j, len(b), sum(y for _, y in b), average([p for p, _ in b])]
            for j, b in enumerate(buckets)
            if b
        ]
        estimates[name] = dict(
            correct=len(rows) - loss,
            regret=loss,
            changed=taken,
            repeated=again,
            false_alarm=false,
            missed=miss,
            brier=average(brier),
            log_loss=average(logs),
            bins=bins,
            net=gain,
            after=post,
        )
    return dict(
        n=len(rows),
        valid=counts,
        previous_failed=sum(1 - x[4] for x in rows),
        correctable=sum(observed),
        swap=estimates,
        events=hashlib.sha256(np.asarray(rows, "<i4").tobytes()).hexdigest(),
    )


def accounts(tape, rows):
    balance = Counter()
    low = Counter()
    win = loss = right = 0
    codes = Counter()
    for r in rows:
        t, p, local = r[:3]
        codes[r[-2]] += 1
        ok = int(tape[t, 10] == r[-1])
        right += ok
        if local == r[-1]:
            continue
        win += ok
        loss += 1 - ok
        for j in (0, p):
            balance[j] += 2 * ok - 1
            low[j] = min(low[j], balance[j])
    require(min(low.values(), default=0) >= -1 and win + loss <= 32, "realized prefix or cost")
    person = min([0, *[b for i, b in low.items() if i]])
    return [
        win - loss,
        win + loss,
        win,
        loss,
        low[0],
        person,
        int(low[0] < 0),
        sum(v < 0 for j, v in low.items() if j),
        codes[2],
        codes[3],
        codes[1],
        right,
    ], balance


def table(rows):
    return {
        arm: [(min if j in (4, 5) else sum)(r[i][j] for r in rows) for j in range(12)]
        for i, arm in enumerate(NAMES)
    }


def verify(har, folder, prior, book, saved):
    data, counts, header = paid(har, folder, prior)
    raw = book / "decisions.gz"
    stamp = hashlib.sha256()
    all_rows = []
    people = Counter()
    phases = [0] * 4
    repeated = []
    lengths = []
    with gzip.open(raw, "rb") as f:
        for i, tape in enumerate(data):
            stats = []
            for arm in NAMES:
                records, decisions, moves = replay(tape, counts, arm)
                for section in (records, decisions):
                    b = np.asarray(section, "<i4").tobytes()
                    require(f.read(len(b)) == b, "available evidence, issue, pending or counterfactual")
                    stamp.update(b)
                metric, net = accounts(tape, records)
                require(metric[0] == sum(x[1] for x in moves), "realized score")
                stats.append(metric)
                if arm == "L":
                    phases[i // 4 % 4] += metric[0]
                    people.update(net)
                    lengths.append(len(decisions))
                    for j, last, *rest in decisions:
                        t, _, _, guess, c = records[j][:5]
                        repeated.append([i, t, c, int(tape[t, -1] == guess), last, *rest])
            all_rows.append(stats)
        require(not f.read(1), "ledger suffix")
    receipt = json.loads((book / "decisions.json").read_bytes())
    require(
        receipt["trace"] == stamp.hexdigest()
        and receipt["archive"] == sha(raw)
        and receipt["tape"] == header
        and receipt["lengths"] == lengths
        and receipt["arms"] == NAMES
        and receipt["horizons"] == list(H),
        "ledger metadata",
    )
    combined = table(all_rows)
    scene = {name: table(all_rows[i::4]) for i, name in enumerate(SCENES)}
    ids = [2, 4, 9, 10, 12, 13, 18, 20, 24]
    owned = [people[i] for i in ids]
    paired = {}
    for i, name in enumerate(NAMES):
        diff = [sum(x[1][0] - x[i][0] for x in all_rows[j : j + 4]) for j in range(0, len(all_rows), 4)]
        paired[name] = [
            sum(diff),
            sum(n > 0 for n in diff),
            diff.count(0),
            sum(n < 0 for n in diff),
            min(diff),
        ]
    matched = swaps(repeated)
    by_scene = {s: swaps([r for r in repeated if r[0] % 4 == i]) for i, s in enumerate(SCENES)}

    def best(column, higher=True):
        a, b, c = [matched["swap"][s][column] for s in "LFM"]
        return a > max(b, c) if higher else a < min(b, c)

    checked = dict(
        calibration=best("brier", False) and best("log_loss", False),
        choice=best("correct"),
        fork=matched["swap"]["L"]["net"][3] > max(matched["swap"][x]["net"][3] for x in "FM"),
        full=combined["L"][0] > max(combined[x][0] for x in "KFMRUG"),
        activity=combined["L"][1] >= max(combined["F"][1], combined["M"][1]),
        worlds=min(v["L"][0] for v in scene.values()) >= 0,
        phases=min(phases) >= 0,
        persons=min(owned) >= 0,
    )
    result = dict(
        schema="tfcd.learned-correction.v1",
        ledger=receipt,
        columns=[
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
        ],
        arms=combined,
        world=scene,
        people=ids,
        person=owned,
        phase=phases,
        paired=paired,
        repeat=matched,
        scenes=by_scene,
        checks=checked,
        advance=all(checked.values()),
        paths=hashlib.sha256(np.asarray(all_rows, "<i4").tobytes()).hexdigest(),
    )
    require(json.loads(saved.read_bytes()) == result, "group statistics")
    require(sha(saved) == sha(ROOT / "research/evidence/learned-correction.json"), "pinned result")
    print(
        "Verified prior, 256 streams, 376,832 decisions,",
        len(repeated),
        "state swaps and all matched forks.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("har", "folder", "prior", "book", "saved"):
        p.add_argument(name, type=Path)
    verify(**vars(p.parse_args()))
