"""Independently rebuild all-payer and one-recipient minima over possible observation errors."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from check_deferred_check import verify_style
from check_paired_receipt import branches, split_rows
from check_qualified_check import SHA, SOURCE, offers, verify_group
from check_query_cost import prepare
from check_validity import ROOT, require, sha

RULES = ("paired", "zero", "one", "two", "all", "stay")


def lower(actions, labels):
    # Leave an unpaid C incorrect. Minimize over each single positive that may be wrong.
    contradiction = any(len(s) == 2 and s[0] != s[1] for s in labels.values())
    positive = [j for j in actions if labels.get(j, ()) in ((True,), (True, True))]
    clean = 2 * len(positive) - len(actions)
    candidates = [clean]
    if not contradiction:
        candidates.extend(clean - 2 for j in positive if len(labels[j]) == 1)
    return min(candidates)


def paths(style, run, *, allow=None):
    require(style in RULES and all(run[i][0][0] > run[i - 1][0][0] for i in range(1, len(run))), "input")
    if style == "paired":
        return branches("replace-1", [(t, y) for (t, _), y in run])
    limit = {"all": None, "zero": 0, "one": 1, "stay": 1, "two": 2}[style]

    def yes_or_no(state, i):
        used, claims = state
        actual = run[i][1]
        for truth in [actual] if used else [actual, not actual]:
            data = (*claims.get(i, ()), truth)
            require(len(data) <= 2, "duplicate")
            yield truth, (used or actual != truth, {**claims, i: data})

    def advance(history, state):
        now = len(history)
        if now == len(run):
            yield history
            return
        marks = state[1]
        chosen = [j for j, a in enumerate(history) if a[0]]
        same = [j for j in chosen if run[j][0][1] == run[now][0][1]]

        def permitted(wire):
            return lower([*chosen, now], wire) >= 0 and (
                limit is None or lower([*same, now], wire) >= -limit
            )

        if permitted(marks) and (allow is None or allow(history)):
            yield from advance((*history, (1, 0, 0, None)), state)
            return
        if style == "stay" and lower(chosen, marks) > 0:
            yield from advance((*history, (0, 0, 0, None)), state)
            return
        for supported, start in yes_or_no(state, now):
            if not supported or permitted(start[1]):
                yield from advance((*history, (int(supported), 1, 0, None)), start)
                continue
            helpful = [j for j in chosen if j not in marks and permitted({**start[1], j: (True,)})]
            earlier = helpful[0] if helpful else None
            options = yes_or_no(start, earlier) if helpful else [(None, start)]
            for _, after in options:
                paid = int(bool(helpful))
                if permitted(after[1]):
                    yield from advance((*history, (1, 1, paid, earlier)), after)
                else:
                    for agreed, end in yes_or_no(after, now):
                        yield from advance((*history, (int(agreed), 2, paid, earlier)), end)

    return list(advance((), (False, {})))


def summary(routes, goal, size, count, first, started, name, *, replay=paths):
    least = low = ordinary = any_loss = 0

    def inspect(style, run):
        nonlocal least, low, ordinary, any_loss
        variants = replay(style, run)
        minima = []
        for decisions in variants:
            net = Counter()
            wall = 0
            total = 0
            for ((_, p), right), (take, _, _, _) in zip(run, decisions, strict=True):
                points = take if right else -take
                net[p] += points
                total += points
                require(total >= 0, "total prefix")
                wall = min(wall, net[p])
            minima.append(wall)
        low = min(low, min(minima))
        least = min(least, minima[0])
        ordinary += minima[0] < 0
        any_loss += min(minima) < 0
        return variants

    stats = verify_style(name, routes, goal, count, size, first, started, branch=inspect)
    stats["saves"] = stats.pop("candidate") and stats["risk"]["single"]["votes"] < started
    require(low >= -{"zero": 0, "one": 1, "two": 2, "stay": 1}.get(name, 1000), "guarantee")
    return dict(**stats, clean_floor=least, any_floor=low, negative=ordinary, possible=any_loss)


def risks(data, origin, people):
    attacks = []
    for code, items in data.items():
        if code[4] != 3:
            continue
        run = [(x[1], x[6] > 0) for x in items]
        variants = paths("paired", run)
        original = variants[0]
        for index, trial in enumerate(reversed(variants[1:]), 1):
            diff = Counter()
            info = []
            for old, new, row in zip(original, trial, items, strict=True):
                key, (tick, p), _, _, _, _, delta, _ = row
                diff[p] += (new[0] - old[0]) * delta
                info.append([tick, key, p + 1, int(delta > 0), *old[:3], *new[:3]])
            for p in sorted(diff):
                if people[p] >= 0 > people[p] + diff[p]:
                    attacks.append(
                        dict(
                            path=[code[0], origin + code[1], code[2], code[3]],
                            person=p + 1,
                            fee=index,
                            clean=people[p],
                            final=people[p] + diff[p],
                            steps=info,
                        )
                    )
    return attacks


def chapter(raw, meta):
    size = meta["population"]
    origin = meta["origin"]
    ids = range(meta["draws"][0] - origin, meta["draws"][1] + 1 - origin)
    baseline = verify_group(raw, size, ids)
    tasks = defaultdict(list)
    for row, event in zip(raw, prepare(raw, draws=ids), strict=True):
        time = int.from_bytes(row[7:9], "big")
        tasks[row[1:6]].append((event[0], (time, event[4]), *event[1:]))
    kept = {label: list(offers(entries, "started")) for label, entries in tasks.items()}
    eligible = {k: v for k, v in kept.items() if v}
    runs = [[e[1:] for e in events] for events in eligible.values()]
    target = baseline["required"]
    first = baseline["methods"]["first"]["risk"]["single"]["votes"]
    original = baseline["methods"]["started"]["risk"]["single"]["votes"]
    methods = {k: summary(runs, target, size, len(raw), first, original, k) for k in RULES}
    attacks = []
    if methods["paired"]["risk"]["single"]["minimum"] < 0:
        people = Counter()
        for key, items in eligible.items():
            if key[4] == 3:
                clean = paths("paired", [(row[1], row[6] > 0) for row in items])[0]
                for x, y in zip(items, clean, strict=True):
                    people[x[5]] += x[6] * y[0]
        attacks = risks(eligible, origin, people)
    return dict(
        size=size,
        events=len(raw),
        paths=len(runs),
        first=first,
        original=original,
        required=target,
        methods=methods,
        attacks=attacks,
    )


def verify(qualified, replay, extra, report):
    root = ROOT / "research"
    result = json.loads(report.read_bytes())
    before = root / "evidence/paired-replay.json"
    earlier = root / "evidence/qualified-check.json"
    prior = root / "evidence/owner-balance.json"
    current = json.loads((extra / "trace.json").read_bytes())
    plan = sha(root / "PERSONAL_LIMIT_PROTOCOL.md")
    require(
        current == dict(protocol=plan, prior=sha(prior), har=SHA, wisdm=SOURCE, trials=current["trials"]),
        "source",
    )
    expected = {k + "-441" for k in ("har", "watch", "phone", "watch-new", "phone-new")}
    require(set(current["trials"]) == expected, "subjects")
    panels = {}
    for folder, tab in (
        (qualified, json.loads(earlier.read_bytes())["trace"]),
        (replay, json.loads(before.read_bytes())["trace"]),
        (extra, current),
    ):
        for name, meta in tab["trials"].items():
            if name in expected:
                require(
                    meta["draws"] == [441, 464]
                    and meta["origin"] == 432
                    and meta["streams"] == 15360
                    and meta["ticks"] == 10444800
                    and meta["population"] == (21 if "new" in name else 30),
                    "population",
                )
            with gzip.open(folder / (name + ".bin.gz"), "rb") as f:
                data = f.read(meta["events"] * 19 + 1)
            require(
                len(data) == meta["events"] * 19 and hashlib.sha256(data).hexdigest() == meta["disputes"],
                "tape",
            )
            panels[name] = {arm: chapter(group, meta) for arm, group in split_rows(data)}
            require(panels[name] == result["panels"][name], "experiment " + name)
            print(name, flush=True)
    require(
        len(panels) == 21
        and result
        == dict(
            schema="tfcd.personal-limit.v1",
            protocol=plan,
            parent=sha(prior),
            prior=sha(before),
            primary="one",
            trace=current,
            panels=panels,
        ),
        "report",
    )
    print(
        "Verified 42 panel results, individual minima, alternative costs and single-vote counterexamples."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qualified", "replay", "extra", "report"):
        parser.add_argument(name, type=Path)
    verify(**vars(parser.parse_args()))
