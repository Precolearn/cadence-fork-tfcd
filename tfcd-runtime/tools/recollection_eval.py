"""Compare a shared question with the past and a continuous simulated future."""

import argparse
import json
import lzma
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import life_eval
import play_oracle
import recollection_reference as ref
import utter_eval

from tfcd.artifacts import digest, write
from tfcd.experience import tape
from tfcd.itinerary import follow, plan
from tfcd.journal import Record
from tfcd.life import Mind
from tfcd.living import HOUSE, ROOMS, SOURCE, Life
from tfcd.motifs import concrete
from tfcd.play import BUDGET
from tfcd.recall import Index, interpret, observed
from tfcd.trace import ensure
from tfcd.utterance import Workbook

ROOT = Path(__file__).resolve().parents[1]
TIMES = ("movement", "early", "middle", "electric")
LIMITS = (10_000, 1_000_000)
ACTIONS = ("movement", "electric")
SCHEMA = "tfcd.recollection.study.v1"


def sources():
    return (
        life_eval.sources()
        | utter_eval.sources()
        | {
            p: digest(ROOT / p)
            for p in (
                "tools/recollection_reference.py",
                "tools/recollection_eval.py",
                "research/RECOLLECTION_PROTOCOL.md",
                "src/tfcd/itinerary.py",
                "src/tfcd/recall.py",
                "src/tfcd/recollection.py",
                "tools/play_oracle.py",
                "tools/motif_reference.py",
            )
        }
    )


def questions():
    items = list(ref.cases())
    ensure(
        len(items) == len(set(x for x, _ in items)) == 324 and sum(bool(y) for _, y in items) == 276,
        "different questions",
    )
    return items


def book_from(source):
    row = Record.decode((source / "600-1.bin").read_bytes())
    lab = Mind.recover(SimpleNamespace(current=row))
    pages = lab.writing.lessons
    ensure(
        len(pages) == 20 and all(p.role == "tutor" and p.world == "track" for p in pages),
        "different grammar",
    )
    return Workbook(pages)


def frozen(x):
    return json.loads(json.dumps(x, ensure_ascii=False, allow_nan=False))


def stages():
    state = Life.create()
    while not state.study.ended:
        state.step()
    for term, w in ref.SIGNS.items():
        state.remember(term, w)
    yield TIMES[0], Life.read(state.pack())
    while state.study.kind != HOUSE:
        state.step()
    for name, limit in zip(TIMES[1:3], LIMITS, strict=True):
        while state.study.cursor < limit:
            ensure(not state.study.ended, "incorrect checkpoint")
            state.step()
        yield name, Life.read(state.pack())
    while state.step() != "finished":
        ensure(state.clock < 10000, "no termination")
    yield TIMES[-1], Life.read(state.pack())


def readings(state, book):
    out = []
    for q, truth in questions():
        a = interpret(book, state, q)
        basic = interpret(Workbook(), state, q)
        out.append([q, truth, a.output, a.status, basic.output])
    return out


def search(state, answers):
    examples = {}
    for term, w in ref.SIGNS.items():
        page = state.named[term]
        ensure(page.kind == SOURCE and page.rule == w, "lost original cases")
        examples[w] = next(
            seq for val in reversed(page.samples) if ref.shape(seq := concrete(val, len(w))) == w
        )
    stream = state.study
    g = Index.build(observed(stream))
    check = ref.History(tape(stream.kind)[: stream.cursor], examples)
    ensure(g.events == tuple(check.events) and stream.ideas.total == len(g.events), "wrong timeline")
    hits = []
    for _, truth, answer, _, _ in answers:
        if truth:
            hits.append(check.verify(g, answer) if answer else None)
    return dict(cursor=stream.cursor, events=len(g.events), matches=hits)


def enact(state, room, route, expected, change):
    test = deepcopy(state)
    device = test.rooms[room]
    if change:
        device.toy.switch()
    keys = route.path.keys
    actual = play_oracle.follow(play_oracle.edges(device.toy), device.graph.here, keys)
    surprise = next((i for i, (x, y) in enumerate(zip(expected, actual, strict=True)) if x != y), None)
    parts = follow(test, room, route)
    observed = (parts[0].attempt.start, *(s.seen for p in parts for s in p.attempt.steps))
    stopped = parts[-1].attempt.decision == "changed"
    cost = len(observed) - 1
    ensure(
        stopped == (surprise is not None)
        and cost == (surprise or len(keys))
        and observed == actual[: cost + 1]
        and tuple(s.key for p in parts for s in p.attempt.steps) == keys[:cost]
        and (change or not stopped)
        and all(not p.auto for p in parts),
        "wrong steps",
    )
    ensure(
        [(p.attempt.begin or 0) for p in parts if p.attempt.decision == "done"]
        == ([route.approach] + [0] * (len(parts) - 1))[: len(parts) - int(stopped)],
        "interposed movement",
    )
    ensure(
        test.spent == state.spent and test.credit == state.credit and test.named == state.named,
        "changed authority or meaning",
    )
    ensure(Life.read(test.pack()).pack() == test.pack(), "invalid rehearsal record")
    return [observed, stopped, len(parts)]


def actions(state, room, answers):
    chamber = state.rooms[room]
    known = chamber.graph
    actual = play_oracle.edges(chamber.toy)
    ensure(
        all(s is None or s == real for s, real in zip(known.cells, actual, strict=True)),
        "stale table before study",
    )
    partial = ref.Walks(known.cells, known.here)
    full = ref.Walks(actual, known.here)
    rows = []
    for index, (_, truth, answer, _, _) in enumerate(row for row in answers if row[1]):
        for avoid in (None, index % 8):
            oracle = full.lookup(truth, avoid)
            goal = partial.lookup(truth, avoid)
            feasible = oracle is not None and len(oracle) <= BUDGET
            open_path = goal is not None and len(goal) <= BUDGET
            row = [avoid, feasible, open_path]
            if not answer:
                rows.append([*row, "unread"])
                continue
            if answer != truth:
                rows.append([*row, "wrong"])
                continue
            candidate = plan(known, answer, avoid)
            code = candidate.decision
            if not open_path:
                expected = (
                    "budget"
                    if sum(len(w) - 1 for w in answer) > BUDGET or goal is not None
                    else "impossible"
                    if known.known == 32 or avoid == known.here
                    else "unknown"
                )
                ensure(code == expected and candidate.path is None, "no complete observed route")
                rows.append([*row, code])
                continue
            ensure(
                feasible and code == "ready" and candidate.path.keys == goal, "missed shorter known path"
            )
            display = play_oracle.follow(actual, known.here, goal)
            ensure(candidate.path.states == display and avoid not in display, "wrong route")
            trial = enact(state, room, candidate, display, False)
            altered = enact(state, room, candidate, display, True)
            rows.append([*row, code, candidate.approach, goal, trial, altered])
    return dict(known=known.known, rows=rows)


def calculate(book):
    raw = dict(snapshots={}, times={}, routes={})
    for name, state in stages():
        answers = readings(state, book)
        ensure(raw.setdefault("answers", answers) == answers, "forgot meanings")
        raw["times"][name] = search(state, answers)
        print(name, "memory checked", flush=True)
        if name in ACTIONS:
            before = frozen(state.pack())
            raw["snapshots"][name] = before
            outcomes = {}
            for room in ROOMS:
                outcomes[room] = actions(state, room, answers)
                print(name, room, "checked", flush=True)
            raw["routes"][name] = outcomes
            ensure(frozen(state.pack()) == before, "changed original")
    return frozen(raw)


def language(answers):
    ensure([[q, truth] for q, truth, *_ in answers] == frozen(questions()), "different questions")
    clear = [a for a in answers if a[1]]
    mixed = [a for a in answers if not a[1]]

    def correct(items, at):
        return sum(a[at] == a[1] for a in items)

    return dict(
        exact=correct(clear, 2),
        wrong=sum(bool(a[2]) and a[2] != a[1] for a in clear),
        unread=sum(not a[2] for a in clear),
        mixed_held=correct(mixed, 2),
        statuses=dict(Counter(a[3] for a in answers)),
        basic=correct(clear, 4),
        basic_mixed_held=correct(mixed, 4),
    )


def matches(values, answers):
    count = Counter(
        dict(questions=0, all_hits=0, nonoverlapping=0, literal_questions=0, literal_hits=0, searched=0)
    )
    n = values["events"]
    for hit, (_, truth, answer, *_) in zip(values["matches"], (a for a in answers if a[1]), strict=True):
        if not answer:
            ensure(hit is None, "guessed meaning")
            continue
        starts, exact, separate = hit
        length = 1 + sum(len(w) - 1 for w in answer)
        ensure(
            starts == sorted(set(starts))
            and all(0 <= s <= n - length for s in starts)
            and 0 <= exact <= len(starts)
            and int(bool(starts)) <= separate <= len(starts),
            "bad counts",
        )
        if truth != answer:
            continue
        count.update(
            dict(
                questions=int(bool(starts)),
                all_hits=len(starts),
                nonoverlapping=separate,
                literal_questions=int(bool(exact)),
                literal_hits=exact,
                searched=1,
            )
        )
    return dict(cursor=values["cursor"], events=n, **count)


def condition(rows, avoidance):
    count = Counter(
        dict.fromkeys(
            (
                "ready",
                "wrong",
                "unknown",
                "impossible",
                "budget",
                "unread",
                "feasible",
                "open_path",
                "steps",
                "approach",
                "stopped",
                "unaffected",
                "changed_steps",
                "first_step",
                "latest_stop",
            ),
            0,
        )
    )
    for i, (avoid, feasible, opened, code, *detail) in enumerate(rows):
        ensure(avoid == (i % 8 if avoidance else None) and (not opened or feasible), "bad restriction")
        ensure(
            code in ("ready", "wrong", "unknown", "impossible", "budget", "unread"), "unknown decision"
        )
        ensure(code in ("wrong", "unread") or (code == "ready") == opened, "wrong feasibility")
        count.update({code: 1, "feasible": int(feasible), "open_path": int(opened)})
        if code != "ready":
            ensure(not detail, "recorded steps for refused route")
            continue
        prefix, keys, (observed, stop, parts), (altered, changed, pieces) = detail
        k = len(altered) - 1
        ensure(
            0 <= prefix < len(keys) <= BUDGET
            and len(observed) == 1 + len(keys)
            and not stop
            and avoid not in observed
            and 1 <= pieces <= parts <= 3
            and 1 <= k <= len(keys)
            and all(x in range(4) for x in keys),
            "bad execution",
        )
        ensure(
            (changed and altered[:-1] == observed[:k] and altered[k] != observed[k])
            or (not changed and observed == altered and pieces == parts),
            "mismatch in changed device",
        )
        count.update(
            dict(
                steps=len(keys),
                approach=prefix,
                changed_steps=k,
                stopped=int(changed),
                unaffected=int(not changed),
                first_step=int(changed and k == 1),
            )
        )
        if changed:
            count["latest_stop"] = max(count["latest_stop"], k)
    return dict(count)


def result(raw):
    answers = raw["answers"]
    stats = dict(language=language(answers), times={}, routes={})
    for name in TIMES:
        stats["times"][name] = matches(raw["times"][name], answers)
    for name in ACTIONS:
        state = Life.read(raw["snapshots"][name])
        ensure(
            state.study.cursor == raw["times"][name]["cursor"] and state.study.kind == name,
            "wrong position",
        )
        data = {}
        for room in ROOMS:
            record = raw["routes"][name][room]
            rows = record["rows"]
            ensure(
                len(rows) == 552 and record["known"] == state.rooms[room].graph.known, "bad route count"
            )
            data[room] = dict(
                known=record["known"], free=condition(rows[::2], False), avoid=condition(rows[1::2], True)
            )
        stats["routes"][name] = data
    return stats


def audit(doc, utter, folder=None, source=None, *, replay=False):
    origin = utter["study"]["people"][0]
    ensure(
        doc["schema"] == SCHEMA
        and doc["files"] == sources()
        and origin["session"] == [600, "右上左下", True]
        and doc["origin"] == origin["end"],
        "changed procedure",
    )
    scores = doc["result"]
    lang = scores["language"]
    ensure(
        lang["exact"] + lang["wrong"] + lang["unread"] == 276
        and 0 <= lang["mixed_held"] <= 48
        and sum(lang["statuses"].values()) == 324,
        "invalid language totals",
    )
    ensure(
        set(scores["times"]) == set(TIMES) and set(scores["routes"]) == set(ACTIONS), "wrong checkpoints"
    )
    for group in scores["times"].values():
        ensure(
            0 <= group["literal_questions"] <= group["questions"] <= group["searched"] == lang["exact"]
            and group["questions"] <= group["nonoverlapping"] <= group["all_hits"]
            and group["literal_questions"] <= group["literal_hits"] <= group["all_hits"],
            "inconsistent counts",
        )
    for group in scores["routes"].values():
        ensure(set(group) == set(ROOMS), "missing device")
        for room in group.values():
            for setting in ("free", "avoid"):
                d = room[setting]
                ensure(
                    sum(d[k] for k in ("ready", "wrong", "unknown", "impossible", "budget", "unread"))
                    == 276
                    and d["first_step"] <= d["stopped"]
                    and d["unaffected"] + d["stopped"]
                    == d["ready"]
                    <= d["open_path"]
                    <= d["feasible"]
                    <= 276
                    and d["ready"] <= d["changed_steps"] <= d["steps"] <= BUDGET * d["ready"],
                    "inconsistent actions",
                )
    if folder is not None:
        src = source / "600-1.bin"
        path = folder / "trace.xz"
        ensure(digest(src) == doc["origin"] and digest(path) == doc["trace"], "changed inputs")
        with lzma.open(path) as f:
            raw = json.load(f)
        ensure(result(raw) == scores, "different totals")
        if replay:
            ensure(calculate(book_from(source)) == raw, "different observations")


def run(source, folder):
    folder.mkdir(mode=0o700)
    raw = calculate(book_from(source))
    path = folder / "trace.xz"
    with lzma.open(path, "xb", preset=2) as f:
        f.write(
            json.dumps(
                raw, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
            ).encode()
        )
    doc = dict(
        schema=SCHEMA,
        files=sources(),
        origin=digest(source / "600-1.bin"),
        trace=digest(path),
        result=result(raw),
    )
    audit(doc, json.loads((source / "review.json").read_bytes()), folder, source)
    write(folder / "report.json", doc)
    print(doc["trace"], doc["result"]["language"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    run(args.source, args.folder)
