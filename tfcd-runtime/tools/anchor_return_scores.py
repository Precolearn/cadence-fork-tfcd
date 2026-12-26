"""Test blind reversals using an unchanged early fallback and a separate choice clock."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import hard_eval as hard
import numpy as np
from fault_eval import demand, save
from learning_eval import SWITCHES
from live_context_eval import DRAWS_ALL, LIMITS, ROOT, train_data
from live_context_scores import account

from tfcd.artifacts import digest

PLAN = "a24f6da5ee4dca0ff82f13b3749c39972483c9b0e1533c1896b0d6c525adb0e6"
PARENT = "77e4e7e6ca6516964e589ff208917e69923d35cdb4ccb17ba7d56ff147ae3c16"
START = 60
WIDTH = 24
ALARMS = ("hot", "line", "moving", "zero", "inverted")
CHOICES = ("gate", "ignore", "retire", "reset", "reference")


def anchors(x, y, home):
    """The 24th receipt arrives before scoring the first calibration prediction."""
    points = x[:WIDTH]
    labels = y[:WIDTH]
    tests = x[WIDTH:]
    norm = x * (1 / np.sqrt((x * x).sum(1)))[:, None]
    dot = norm[WIDTH:] @ norm[:WIDTH].T
    idx = np.argsort(-dot, axis=1, kind="stable")[:, :3]
    weights = np.maximum(0, np.take_along_axis(dot, idx, axis=1) - 0.7) / 0.3
    hot = (((2 * labels[idx] - 1) * weights).sum(1) > 0).astype(int).tolist()
    demand(hot[0] == home[WIDTH], "local at freeze")
    line = hard.ridge_pred(hard.ridge_fit(points, labels), tests).tolist()
    return dict(
        hot=hot, line=line, moving=home[WIDTH:], zero=[0] * len(tests), inverted=[1 - v for v in hot]
    )


def monitor(guess, receipt, threshold):
    """Only read j before deciding j+1. No input for a world or its hidden changes."""
    warm = START - WIDTH
    demand(len(guess) == len(receipt) and len(guess) > warm and threshold > 0, "stream")
    ones = sum(guess[:warm])
    right = sum(guess[j] == receipt[j] for j in range(warm))
    ready = right >= 24 and 3 <= ones <= warm - 3
    level = direction = 0
    states = []
    ticks = []
    for j in range(warm, len(guess)):
        if ready and j > warm:
            correct = (guess[j - 1] ^ direction) == receipt[j - 1]
            level = max(0, level + (-1 if correct else 1))
            if level == threshold:
                ticks.append(j + WIDTH)
                direction ^= 1
                level = 0
        states.append(direction)
    return ready, right, ticks, states


def evaluate(guess, y, result, cuts):
    ready, right, ticks, states = result
    errors = sum((a ^ b) != z for a, b, z in zip(guess[START - WIDTH :], states, y[START:], strict=True))
    wrong = sum(s != (sum(c <= t for c in cuts) % 2) for t, s in enumerate(states, START))
    alarms = Counter(
        armed=int(ready),
        calibration=right,
        bells=len(ticks),
        raw=sum(v == w for v, w in zip(guess[START - WIDTH :], y[START:], strict=True)),
        oriented=len(states) - errors,
        wrong=wrong,
    )
    for k, c in enumerate(cuts):
        stop = cuts[k + 1] if k + 1 < len(cuts) else len(y)
        found = [t - c for t in ticks if c < t < stop and states[t - START] == 1 - k % 2]
        if not found:
            alarms["miss"] += 1
        else:
            alarms["on_time" if found[0] <= 42 else "late"] += 1
            alarms["longest"] = max(alarms["longest"], found[0])
    alarms["outside"] = sum(not any(c < t <= c + 42 for c in cuts) for t in ticks)
    alarms["extra"] = len(ticks) - alarms["on_time"] - alarms["late"]
    alarms["exact"] = int(ready and alarms["on_time"] == len(cuts) == len(ticks))
    return alarms


def leaders(options, y, owners, ticks):
    def blank():
        return [0] * len(options)

    scores = defaultdict(blank)
    after = defaultdict(blank)
    pre = []
    post = []
    changes = set(ticks)
    for t, who in enumerate(owners):
        if t:
            j = t - 1
            person = owners[j]
            h = int(options[0][j] == y[j])
            for i, col in enumerate(options):
                net = int(col[j] == y[j]) - h
                scores[person][i] += net
                after[person][i] += net
        if t in changes:
            after.clear()
        if t >= START:
            # H has score zero and wins any tie at zero.
            for book, out in ((scores, pre), (after, post)):
                head = book[who].index(max(book[who]))
                out.append(options[head][t])
    return pre, post


def actions(options, y, owners, guess, state, mark):
    ready, _, ticks, directions = state
    main, reset = leaders(options, y, owners, ticks)
    h = options[0][START:]
    gate = [v if ready and not d else b for v, d, b in zip(main, directions, h, strict=True)]
    end = ticks[0] - START if ticks else len(h)
    retire = main[:end] + h[end:] if ready else h
    ref = [g ^ v for g, v in zip(guess[START - WIDTH :], directions, strict=True)] if ready else h
    outcomes = {}
    for tag, offered in zip(CHOICES, (gate, main, retire, reset if ready else h, ref), strict=True):
        offers = [int(a == w) - int(b == w) for a, b, w in zip(offered, h, y[START:], strict=True)]
        used = account(offers, owners[START:], 1, "one")
        balance = Counter()
        for u, d in zip(owners[START:], used, strict=True):
            balance[u] += d
            demand(balance[u] >= -1, "personal floor")
        mark.update(bytes(offered))
        mark.update(bytes(k + 1 for k in used))
        outcomes[tag] = Counter(
            net=sum(used),
            wins=used.count(1),
            loss=used.count(-1),
            down=sum(v < 0 for v in balance.values()),
        )
    return outcomes


def run_group(stream, track, world, bank, people, old):
    mark = hashlib.sha256()
    totals = {}
    tests = {}
    rows = []
    h = k = 0
    cuts = SWITCHES if world == "reversing" else ()
    for i in range(20):
        record = json.loads(next(stream))
        demand((record["track"], record["world"], record["index"]) == (track, world, i), "order")
        rng = np.random.default_rng([DRAWS_ALL[track] + i + 200, hard.SEEDS["real_tr"]])
        x, raw, indices = hard.draw_balanced(bank[0], bank[1], rng)
        y = list(map(int, record["truth"]))
        ids = record["owners"]
        demand(
            people[indices].tolist() == ids
            and y == [int(v) ^ hard.rule_at(t, bool(cuts)) for t, v in enumerate(raw)],
            "labels",
        )
        cols = {}
        for arm in LIMITS:
            path = record["paths"][arm]
            cols[arm] = [list(map(int, s)) for s in (path["home"], path["default"], *path["banks"])]
        home = cols["native"][0]
        demand(home == cols["dual64"][0], "shared local")
        h += sum(v == home[t] for t, v in enumerate(y) if t >= START)
        k += sum(v == int(record["knn"][t]) for t, v in enumerate(y) if t >= START)
        guesses = anchors(x, np.array(y), home)
        for key in ALARMS:
            guess = guesses[key]
            mark.update(bytes(guess))
            for trigger in (14, 8):
                label = f"{key}/{trigger}"
                result = monitor(guess, y[WIDTH:], trigger)
                ready, right, ticks, states = result
                mark.update(bytes([ready, *states]))
                info = evaluate(guess, y, result, cuts)
                count = totals.setdefault(label, Counter())
                latest = info.pop("longest", 0)
                count.update(info)
                count["longest"] = max(count["longest"], latest)
                if key == "hot" and trigger == 14:
                    rows.append([int(ready), right, ticks, info["wrong"]])
                if key not in ("hot", "line"):
                    continue
                for arm in LIMITS:
                    name = label + "/" + arm
                    panel = tests.setdefault(name, {m: Counter() for m in CHOICES})
                    for m, v in actions(cols[arm], y, ids, guess, result, mark).items():
                        panel[m].update(v)
    for arm in LIMITS:
        demand((h, k) == (old[arm]["home"], old[arm]["knn"]), "baselines")
    return dict(home=h, knn=k, alarms=totals, choices=tests, trace=mark.hexdigest(), rows=rows)


def score(har, folder):
    parent = ROOT / "research/evidence/live-context.json"
    demand(
        digest(ROOT / "research/ANCHOR_RETURN_PROTOCOL.md") == PLAN and digest(parent) == PARENT, "pinned"
    )
    ref = json.loads(parent.read_bytes())
    data = folder / "live.gz"
    demand(
        digest(har) == ref["trace"]["har"]
        and digest(data) == ref["trace"]["ledger"]
        and json.loads((folder / "live.json").read_bytes()) == ref["trace"],
        "input",
    )
    bank, people = train_data(har)
    results = {}
    with gzip.open(data, "rt") as stream:
        for track in DRAWS_ALL:
            for world in ("reversing", "fixed"):
                name = track + "/" + world
                cell = run_group(stream, track, world, bank, people, ref["cells"][name]["arms"])
                results[name] = cell
                print(
                    name,
                    cell["alarms"]["hot/14"]["exact"],
                    cell["choices"]["hot/14/native"]["gate"]["net"],
                    flush=True,
                )
        demand(not stream.read(), "trailing paths")
    return dict(schema="tfcd.anchor-return.v1", protocol=PLAN, parent=PARENT, cells=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "folder", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    save(args.output, score(args.har, args.folder))
