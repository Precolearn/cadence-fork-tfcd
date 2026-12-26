"""Reconstruct controls from raw HAR, prefix extrema and per-receiver mistake tables."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from check_context_lock import ROOT, bank, check, sample, votes
from check_frozen_context import weighted
from check_live_context import TRACKS, membership, subjects
from check_vote_offset import DRAW

from tfcd.artifacts import digest


def forecasts(x, y, moving):
    # Augment least squares, leaving the intercept unpenalized.
    design = np.column_stack([x, np.ones(len(x))])
    reg = np.eye(5)[:4]
    w = np.linalg.lstsq(np.vstack([design[:24], reg]), np.r_[y[:24], np.zeros(4)], rcond=None)[0]
    line = design[24:] @ w >= 0.5
    unit = x / np.linalg.norm(x, axis=1)[:, None]
    early = weighted(unit[:24], y[:24], unit[24:], np.arange(24))
    return [early, line, moving[24:], np.zeros(len(x) - 24, dtype=int), ~early]


def shifts(raw, truth, level):
    # This is a verifier. Locate the first prefix rise from the minimum
    # over all possible starting points, then restart in the other direction.
    delta = np.where(raw != truth, 1, -1)
    score = int(np.count_nonzero(delta[:36] < 0))
    enabled = score >= 24 and 3 <= np.count_nonzero(raw[:36]) <= 33
    marks = []
    pos = 36
    while enabled and pos < len(delta) - 1:
        prefix = np.r_[0, np.cumsum(delta[pos:-1]) * (1 if len(marks) % 2 == 0 else -1)]
        choice = np.flatnonzero(prefix - np.minimum.accumulate(prefix) >= level)
        if not len(choice):
            break
        pos += int(choice[0])
        marks.append(24 + pos)
    states = np.searchsorted(marks, np.arange(60, len(truth) + 24), side="right") % 2
    return enabled, score, marks, states


def detect(v, solution, truth, changes):
    active, right, marks, orientation = solution
    stamps = np.arange(60, len(truth))
    desired = np.searchsorted(changes, stamps, side="right") % 2
    targets = truth[60:]
    report = Counter(
        armed=int(active),
        calibration=right,
        bells=len(marks),
        raw=int(np.count_nonzero(v[36:] == targets)),
        oriented=int(np.count_nonzero((v[36:] ^ orientation) == targets)),
        wrong=int(np.count_nonzero(desired != orientation)),
        longest=0,
    )
    # Assign each alarm to its most recent change. An alarm at the cut
    # has not yet received the first changed answer and cannot count.
    delays = {}
    false = 0
    for i, t in enumerate(marks, 1):
        crossed = sum(s <= t for s in changes)
        if not any(s < t <= s + 42 for s in changes):
            false += 1
        if crossed and changes[crossed - 1] < t and i % 2 == crossed % 2:
            delays.setdefault(crossed, t - changes[crossed - 1])
    for k in range(1, len(changes) + 1):
        if k not in delays:
            report["miss"] += 1
        elif delays[k] > 42:
            report["late"] += 1
        else:
            report["on_time"] += 1
    report["longest"] = max(delays.values(), default=0)
    report["outside"] = false
    report["extra"] = len(marks) - len(delays)
    report["exact"] = int(active and not report["extra"] and report["on_time"] == len(changes))
    return report


def picks(table, truth, people, restarts):
    loss = (table != truth[:, None]).astype(int)
    out = np.empty((2, len(truth)), dtype=int)
    for user in set(people):
        idx = np.flatnonzero(people == user)
        cum = np.vstack((np.zeros(table.shape[1], dtype=int), loss[idx].cumsum(0)))
        start = np.zeros(len(idx), int)
        for cut in restarts:
            start[idx >= cut] = np.searchsorted(idx, cut)
        out[0, idx] = table[idx, cum[:-1].argmin(1)]
        out[1, idx] = table[idx, (cum[:-1] - cum[start]).argmin(1)]
    return out[:, 60:]


def replay(answer, local, truth, users, digest_):
    budget = defaultdict(lambda: 1)
    log = bytearray()
    wins = loss = 0
    for a, h, y, who in zip(answer, local, truth, users, strict=True):
        issue = h if not budget[who] else a
        reward = int(issue == y)
        default = int(reward == (issue == h))
        credit = reward - default
        budget[who] += credit
        check(budget[who] >= 0, "deficit")
        log.append(credit + 1)
        wins += credit == 1
        loss += credit == -1
    digest_.update(answer.astype("u1").tobytes())
    digest_.update(log)
    return Counter(net=wins - loss, wins=wins, loss=loss, down=list(budget.values()).count(0))


def choices(book, solution, guess, table, truth, users, mark):
    eligible, _, switch, state = solution
    h = table[60:, 0]
    long, short = picks(table, truth, users, switch)
    ban = state.cumsum() > 0
    for name, answer in (
        ("gate", np.where(state, h, long)),
        ("ignore", long),
        ("retire", np.where(ban, h, long)),
        ("reset", short),
        ("reference", guess[36:] ^ state),
    ):
        selected = answer if eligible or name == "ignore" else h
        book.setdefault(name, Counter()).update(replay(selected, h, truth[60:], users[60:], mark))


def bits(s):
    return np.frombuffer(s.encode(), dtype="u1").astype(int) - 48


def group(pool, meta, stream, track, world):
    mark = hashlib.sha256()
    alarms = {}
    selection = {}
    rows = []
    h = k = 0
    cuts = [160, 300, 420, 560] if world == "reversing" else []
    for i in range(20):
        row = json.loads(next(stream))
        check((track, world, i) == (row["track"], row["world"], row["index"]), "sequence")
        (x, y), _ = sample(pool, None, i, True, draw=DRAW[track])
        for t in cuts:
            y[t:] ^= 1
        users = np.array(subjects(*meta, 200 + i + DRAW[track]))
        check(users.tolist() == row["owners"] and y.tolist() == list(map(int, row["truth"])), "stream")
        (knn, _), (home, _) = votes(x, y, x[:0], lengths=(48,))
        check(knn == row["knn"], "knn")
        moving = bits(home)
        h += int((moving[60:] == y[60:]).sum())
        k += int((bits(knn)[60:] == y[60:]).sum())
        cols = {}
        for arm in ("native", "dual64"):
            p = row["paths"][arm]
            check(p["home"] == home, "home")
            cols[arm] = np.column_stack([bits(c) for c in [home, p["default"], *p["banks"]]])
        labels = ["hot", "line", "moving", "zero", "inverted"]
        for key, raw in zip(labels, forecasts(x, y, moving), strict=True):
            guess = raw.astype(int)
            mark.update(guess.astype("u1").tobytes())
            for level in (14, 8):
                tag = key + "/" + str(level)
                state = shifts(guess, y[24:], level)
                ok, correct, events, phase = state
                mark.update(bytes([int(ok)]))
                mark.update(phase.astype("u1").tobytes())
                parts = detect(guess, state, y, cuts)
                if tag == "hot/14":
                    rows.append([int(ok), correct, events, parts["wrong"]])
                counters = alarms.setdefault(tag, Counter())
                counters["longest"] = max(counters["longest"], parts.pop("longest"))
                counters.update(parts)
                if key in ("hot", "line"):
                    for model, opts in cols.items():
                        choices(
                            selection.setdefault(tag + "/" + model, {}),
                            state,
                            guess,
                            opts,
                            y,
                            users,
                            mark,
                        )
    return dict(home=h, knn=k, alarms=alarms, choices=selection, trace=mark.hexdigest(), rows=rows)


def verify(har, folder, report):
    parent = ROOT / "research/evidence/live-context.json"
    trace = json.loads(parent.read_bytes())["trace"]
    check(
        trace["har"] == digest(har)
        and digest(folder / "live.gz") == trace["ledger"]
        and json.loads((folder / "live.json").read_bytes()) == trace,
        "capture",
    )
    cells = {}
    pool = bank(har)
    meta = membership(har)
    with gzip.open(folder / "live.gz", "rt") as stream:
        for track in TRACKS:
            for world in ("reversing", "fixed"):
                name = track + "/" + world
                c = group(pool, meta, stream, track, world)
                for key in c:
                    check(c[key] == report["cells"][name][key], name + "/" + key)
                cells[name] = c
                print(name, flush=True)
        check(not stream.read(), "tail")
    check(
        report
        == dict(
            schema="tfcd.anchor-return.v1",
            protocol=digest(ROOT / "research/ANCHOR_RETURN_PROTOCOL.md"),
            parent=digest(parent),
            cells=cells,
        ),
        "all fields",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "folder", "report"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    verify(args.har, args.folder, json.loads(args.report.read_bytes()))
    print("Verified frozen and moving votes, orientation changes, costs and every choice.")
