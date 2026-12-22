"""Enumerate simulator trajectories and replay a fixed set of missions with hidden reversals."""

import argparse
import json
import lzma
from collections import Counter
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pattern_eval as base
import scout_eval as fmt
import station_trace

from tfcd.artifacts import digest, write
from tfcd.induction import Model
from tfcd.intervention import Interventions
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.pattern_action import COURSES, teach, try_goal
from tfcd.pattern_book import Goal, PatternBook, Trial
from tfcd.pattern_samples import example, pool
from tfcd.pattern_search import search
from tfcd.patterns import SHAPES
from tfcd.trace import ensure
from tfcd.worlds import NAMES, Plant

POINTS = tuple(product(range(5), repeat=2))
GOALS = tuple(Goal(w) for w in COURSES) + tuple(
    Goal(w, v, negative) for w in COURSES for v in COURSES if w != v for negative in (False, True)
)
SERIES = (
    Goal("歸巢", "折返"),
    Goal("初訪", "歸巢", True),
    Goal("繞行", "單圈"),
    Goal("繞行", "單圈"),
    Goal("折返", "歸巢", True),
    Goal("歸巢", "折返", True),
)
SEEDS = tuple(range(200, 220))
DONE = frozenset(sorted(SHAPES, key=lambda s: (len(s), s))[:7])
KEYS = tuple(seq for n in range(2, 7) for seq in product(range(4), repeat=n))
MODES = ("A", "B", "C")


def sources():
    return base.sources() | station_trace.sources(
        "tools/roam_eval.py",
        "research/ROAM_PROTOCOL.md",
        "src/tfcd/pattern_review.py",
        "src/tfcd/pattern_action.py",
        "src/tfcd/pattern_search.py",
        "src/tfcd/pattern_book.py",
    )


def truth(word, series):
    start = series[0]
    end = series[-1]
    return {
        "歸巢": start == end,
        "折返": series[-3] == end,
        "初訪": end not in series[:-1],
        "繞行": start == end and len(set(series)) >= 3,
        "單圈": start == end and len(set(series[:-1])) == len(series) - 1,
    }[word]


def goal_true(goal, series):
    return truth(goal.word, series) and (not goal.second or truth(goal.second, series) != goal.negate)


def taught():
    book = PatternBook()
    tick = 0
    for word, teacher in COURSES.items():
        while q := book.get(word).ask():
            scene = pool()[q.key]
            yes = example(teacher, scene)
            ensure(yes == truth(word, scene.masks), "teacher mismatch")
            tick += 1
            book = book.teach(word, q.key, yes, teacher, tick)
    return book


def agree(book):
    # Directly count disagreements. No packed update, overlay, or planner.
    labels = {v.word: [(base.bit(y.key), y.yes) for y in v.labels] for v in book.words}
    allowed = {}
    for word, pairs in labels.items():
        counts = [sum(bool(k & t) != v for k, v in pairs) for t in base.RULES]
        ensure(0 in counts and len({v for _, v in pairs}) == 2, "no positive and negative rule")
        allowed[word] = [row for row, n in zip(base.RULES, counts, strict=True) if n <= 1]
    ready = {}
    for goal in GOALS:
        valid = set()
        for s in SHAPES:
            bit = base.bit(s)
            if all(t & bit for t in allowed[goal.word]) and (
                not goal.second or all(bool(t & bit) != goal.negate for t in allowed[goal.second])
            ):
                ensure(goal_true(goal, s), "wrong condition transfer")
                valid.add(s)
        learned = {y.key for word in goal.words() for y in book.get(word).labels}
        ready[goal] = (valid, learned)
    return ready


def order(path):
    names = list(dict.fromkeys(path))
    return "".join(chr(65 + names.index(p)) for p in path)


def transitions(plant):
    table = {}
    model = Model(5)
    tick = 0
    for _ in range(2):
        for p in POINTS:
            for k in range(4):
                y = plant.transition(p, k)
                table[p, k] = y
                tick += 1
                model.ingest(p, k, y, tick)
    model.consolidate()
    ensure(all(model.infer(p, k) == v for (p, k), v in table.items()), "incomplete model")
    return model, table


def enumerate_keys(table, start, avoid):
    paths = {}
    for keys in KEYS:
        route = [start]
        for k in keys:
            now = route[-1]
            y = table[now, k]
            if now == y or y == avoid:
                break
            route.append(y)
        else:
            s = order(route)
            # KEYS is strictly ordered by number of keys and lexicographic tie-break.
            paths.setdefault(s, (keys, tuple(route)))
    return paths


def compare_paths(book, write_row):
    agreements = agree(book)
    aims = {g: book.intent(g) for g in GOALS}
    counts = {mode: Counter() for mode in ("normal", "avoid", "copy")}
    for world in NAMES:
        model, table = transitions(Plant(world, 200))
        for start in POINTS:
            avoid = ((start[0] + 1) % 5, start[1])
            plain = enumerate_keys(table, start, None)
            blocked = enumerate_keys(table, start, avoid)
            for mode, paths, skip, done, cases in (
                ("normal", plain, None, frozenset(), [(g, None) for g in GOALS]),
                ("avoid", blocked, avoid, DONE, [(g, None) for g in GOALS]),
                (
                    "copy",
                    plain,
                    None,
                    frozenset(),
                    [(Goal(w), s) for s in SHAPES for w in ("歸巢", "初訪")],
                ),
            ):
                total = counts[mode]
                for g, required in cases:
                    valid, trained = agreements[g]
                    desired = valid if required is None else valid & {required}
                    possible = [
                        (s in done, s in trained, len(keys), keys, path)
                        for s in desired & paths.keys()
                        for keys, path in [paths[s]]
                    ]
                    expected = min(possible)[3:] if possible else None
                    decision = search(model, start, aims[g], avoid=skip, done=done, required=required)
                    actual = decision.result
                    ensure(expected == actual, "suboptimal or unsound route")
                    ensure(
                        decision.alternatives == len(desired) and decision.probes <= 100, "search bound"
                    )
                    if actual:
                        ensure(
                            goal_true(g, actual.path) and order(actual.path) == actual.key,
                            "teacher disagreed",
                        )
                    total.update(
                        dict(
                            tests=1,
                            possible=bool(actual),
                            incompatible=not desired,
                            unreachable=bool(desired and not possible),
                            visits=decision.visits,
                            probes=decision.probes,
                            new=int(actual is not None and actual.key not in trained),
                        )
                    )
                    write_row([world, start, mode, g, required, decision])
    return counts


@contextmanager
def repeatable():
    # Reproducible controller mode for the offline comparison only.
    def replay(seed, **kwargs):
        return Interventions(seed, randomize=False, **kwargs)

    with patch("tfcd.continuity.Interventions", replay):
        yield


def run_session(seed, method, shift, book):
    rows = []
    with TemporaryDirectory() as d, repeatable():
        root = Path(d) / "store"
        initialize(root)
        with journal(root) as writer:
            lab = Lab(writer, seed)
            for word, teacher in COURSES.items():
                while lab.mind.patterns.get(word).ask():
                    teach(lab, word, teacher)
                    ensure(Mind.recover(writer).patterns == lab.mind.patterns, "lost lesson")
            ensure(lab.mind.patterns == book, "different course")
            start = writer.current.digest
            for world in NAMES:
                for index, goal in enumerate(SERIES, 1):
                    if shift and index == 3:
                        lab.worlds[world].reverse = True
                    if method == "A":
                        lab.mind.live = None
                        lab.mind.trial_budget = 0
                    m = lab.mind
                    event = try_goal(lab, goal, world, fit=method == "C")
                    ensure(lab.mind is m and not lab.revoked, "uncommitted move")
                    r = writer.current
                    old = Mind.recover(writer)
                    ensure(
                        old.patterns == m.patterns and old.live is None and not old.trial_budget,
                        "trial survived reboot",
                    )
                    trial = m.patterns.trials[-1] if "tick" in event else None
                    rows.append(
                        [
                            world,
                            index,
                            event,
                            r.tick,
                            r.reserved,
                            r.digest,
                            len(r.data),
                            m.trial_budget,
                            m.ready(world),
                            trial.pack() if trial else None,
                        ]
                    )
        with journal(root) as reopened:
            fresh = Lab(reopened, seed)
            ensure(
                fresh.mind.pack() == m.pack() and not fresh.mind.live and not fresh.mind.trial_budget,
                "reopening changed knowledge",
            )
            ensure(reopened.current.digest == rows[-1][5], "last commit lost")
    return [seed, method, shift, start, rows]


def check_session(item, book, agreements):
    seed, method, shift, previous, rows = item
    total = Counter()
    orderings = {}
    budget = ceiling = 0
    tick = sum(len(w.labels) for w in book.words)
    live = None
    ensure(len(rows) == len(NAMES) * len(SERIES), "missing orders")
    for row, (place, number) in zip(rows, product(NAMES, range(1, len(SERIES) + 1)), strict=True):
        world, index, event, now, spent, stamp, size, left, ready, record = row
        ensure(0 < size < 256 * 1024, "incorrect state size")
        goal = SERIES[index - 1]
        ensure(
            (world, index) == (place, number)
            and Goal(*event["goal"]) == goal
            and event["world"] == world,
            "different task order",
        )
        refresh = event["steps"]
        require = method == "A" or live != world or budget < (6 if method == "B" else 1)
        ensure(0 <= refresh <= 1800 and (bool(refresh) or not require), "unqualified reuse")
        if method != "C":
            ensure(bool(refresh) == require, "unexpected observation")
        if refresh:
            ceiling += 1800
            budget = 16
            tick += refresh
        ensure(spent == ceiling, "exceeded observation ceiling")
        moved = 0
        kind = event["kind"]
        if record is None:
            ensure(kind in ("unreachable", "uncertain"), "missing execution")
            if not ready:
                budget = 0
        else:
            trial = Trial.load(record, tick, now)
            ensure(
                trial.world == world and trial.start == tick and trial.goal == goal and trial.tick == now,
                "missing actions",
            )
            valid, trained = agreements[goal]
            s = order(trial.expected)
            ensure(
                goal_true(goal, trial.expected) and s in valid and s == event["key"] == trial.key,
                "wrong intention",
            )
            plant = Plant(world, seed, reverse=shift and index >= 3)
            x = trial.seen[0]
            positions = [x]
            for k, y in zip(trial.keys, trial.expected[1:], strict=True):
                x = plant.transition(x, k)
                positions.append(x)
                if x != y:
                    break
            ensure(
                tuple(positions) == trial.seen and len(trial.keys) <= budget,
                "did not stop at first discrepancy",
            )
            if not refresh:
                ensure(trial.source == previous, "unrelated evidence")
            prior = orderings.setdefault((world, goal), set())
            ensure(
                (s not in trained) == event["unseen"] and (s in prior) == event["repeated"],
                "untrue novelty",
            )
            moved = len(positions) - 1
            tick += moved
            budget -= moved
            if trial.success:
                prior.add(s)
                ensure(kind == "travel" and order(positions) == s, "wrong completion")
                total["untaught"] += int(s not in trained)
                total["repeated"] += event["repeated"]
            else:
                ensure(kind == "mismatch" and not ready, "continued after mismatch")
                budget = 0
                total["first"] += int(moved == 1)
        ensure((budget, tick) == (left, now), "unrecorded steps")
        live = world if ready else None
        previous = stamp
        total.update(
            dict(
                orders=1,
                refresh=int(refresh > 0),
                observations=refresh,
                moves=moved,
                reserved=1800 * int(refresh > 0),
            )
        )
        total[kind] += 1
        total[str(index) + "_" + kind] += 1
    return dict(stats=total, bytes=rows[-1][6], digest=previous)


def sessions(book, *, sink=None, stream=None, replay=False):
    agreements = agree(book)
    totals = {}
    details = {}
    for shift in (False, True):
        for method in MODES:
            label = ("changed-" if shift else "fixed-") + method
            summary = Counter()
            per_seed = []
            for seed in SEEDS:
                if stream:
                    row = json.loads(next(stream))
                    ensure(row[:3] == [seed, method, shift], "wrong schedule")
                    if replay:
                        ensure(
                            fmt.dump(run_session(seed, method, shift, book)) == fmt.dump(row),
                            "nonrepeatable session",
                        )
                else:
                    row = run_session(seed, method, shift, book)
                    sink.write(fmt.dump(row) + b"\n")
                outcome = check_session(row, book, agreements)
                summary.update(outcome["stats"])
                per_seed.append(outcome)
            totals[label] = summary
            details[label] = per_seed
            if sink:
                print(label, dict(summary), flush=True)
    if stream:
        ensure(next(stream, None) is None, "surplus trials")
    return totals, details


def run(out):
    before = sources()
    runtime = station_trace.runtime()
    out.mkdir(mode=0o700)
    book = taught()
    write(out / "lessons.json", book.pack())
    for name in ("life.py", "lab.py"):
        (out / name).write_bytes((base.ROOT / "src/tfcd" / name).read_bytes())
    with lzma.open(out / "plans.xz", "xb", preset=1) as f:
        plans = compare_paths(book, lambda row: f.write(fmt.dump(row) + b"\n"))
    print("enumeration", plans, flush=True)
    with lzma.open(out / "sim.xz", "xb", preset=1) as f:
        totals, per_seed = sessions(book, sink=f)
    ensure(sources() == before and runtime == station_trace.runtime(), "source changed during experiment")
    return dict(
        schema="tfcd.roam.v1",
        sources=before,
        runtime=runtime,
        plans=plans,
        totals=totals,
        seeds=per_seed,
        raw={k: digest(out / k) for k in ("plans.xz", "lessons.json", "sim.xz")},
    )


def confirm(stream, x):
    ensure(next(stream) == fmt.dump(x) + b"\n", "non-optimal archived route")


def audit(doc, folder=None, *, verify=False):
    ensure(doc["schema"] == "tfcd.roam.v1" and doc["sources"] == sources(), "method changed")
    for name, n in (("normal", 45), ("avoid", 45), ("copy", 2 * 277)):
        z = doc["plans"][name]
        ensure(
            n * 75 == z["tests"] == z["possible"] + z["unreachable"] + z["incompatible"]
            and 0 <= z["new"] <= z["possible"]
            and z["probes"] <= 100 * z["tests"],
            "wrong planning denominator",
        )
    for name in (k + "-" + mode for k in ("fixed", "changed") for mode in MODES):
        combined = Counter()
        ensure(len(doc["seeds"][name]) == len(SEEDS), "missing seed")
        for item in doc["seeds"][name]:
            combined.update(item["stats"])
        ensure(
            combined == doc["totals"][name]
            and combined["orders"] == len(SERIES) * len(SEEDS) * len(NAMES)
            and combined["orders"]
            == sum(combined[k] for k in ("travel", "mismatch", "uncertain", "unreachable"))
            and combined["refresh"] * 1800 == combined["reserved"] >= combined["observations"],
            "unmatched orders",
        )
    if folder:
        for k in ("plans.xz", "lessons.json", "sim.xz"):
            ensure(digest(folder / k) == doc["raw"][k], "altered trial")
        for k in ("lab.py", "life.py"):
            ensure(digest(folder / k) == doc["runtime"]["src/tfcd/" + k], "wrong runtime")
        ensure(fmt.read(folder / "report.json") == doc, "different report")
        book = taught()
        ensure(fmt.dump(book.pack()) == fmt.dump(fmt.read(folder / "lessons.json")), "different lessons")
        if verify:
            with lzma.open(folder / "plans.xz") as r:
                plans = compare_paths(book, lambda x: confirm(r, x))
                ensure(next(r, None) is None and plans == doc["plans"], "incorrect solver")
        with lzma.open(folder / "sim.xz") as r:
            totals, details = sessions(book, stream=r, replay=verify)
            ensure(totals == doc["totals"] and details == doc["seeds"], "different simulator statistics")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    opt = p.parse_args()
    report = run(opt.out)
    write(opt.out / "report.json", report)
    audit(report, opt.out if opt.verify else None, verify=opt.verify)
    print("checked", report["raw"])
