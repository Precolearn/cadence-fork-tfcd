"""Transfer learned dynamics without exposing source names to the decision procedure."""

import argparse
import json
import lzma
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import play_oracle
import recollection_eval as prev
import relay_reference as oracle

from tfcd.artifacts import digest, write
from tfcd.correspondence import translate
from tfcd.living import ROOMS, Life
from tfcd.play import BUDGET, CAPACITY, Map
from tfcd.relay import decide, enact, survey
from tfcd.relay_book import Library, Walk
from tfcd.relay_space import KIND, Rig
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(6000, 6096)
CUTS = (8, 12, 16, 24, 48)
SCHEMA = "tfcd.relay.v1"


def sources():
    return prev.sources() | {
        p: digest(ROOT / p)
        for p in (
            "src/tfcd/correspondence.py",
            "src/tfcd/relay.py",
            "src/tfcd/relay_space.py",
            "src/tfcd/relay_book.py",
            "tools/relay_eval.py",
            "tools/relay_reference.py",
            "research/RELAY_PROTOCOL.md",
        )
    }


def learn():
    initial = Library.initialize(5101)
    current = initial
    stages = []
    for j, name in enumerate(KIND[3:]):
        current = current.begin(name, 5201 + j)
        decisions = []
        for _ in range(8):
            current, reply = current.check(BUDGET, verify=True)
            decisions.append([reply.reason, len(reply.contacts), reply.belief.count])
            if reply.reason == "observed":
                break
        stages.append(decisions)
        current = current.adopt()
        ensure(Library.read(current.pack(), current.cost) == current, "memory lost")
    for w in current.old:
        truth = oracle.hidden(Rig.make(w.design, w.seed))
        _, record = oracle.verify(w.contacts, w.initial, truth)
        ensure(record == truth and tuple(w.graph.cells) == record, "unverified training map")
    return initial, current, stages


def examine(bank, name, seed, active, reference):
    toy = Rig.make(name, seed)
    here = toy.sense()
    graph = Map(here)
    truth = oracle.hidden(toy)
    calls = []
    for _ in range(2):
        stop = survey(bank, graph, toy.press, BUDGET, active=active)
        calls.extend(stop.contacts)
        if stop.reason not in ("budget", "no_frontier"):
            break
    b = stop.belief
    x, cells = oracle.verify(calls, here, truth)
    ensure(x == b.at == graph.here and cells == b.evidence == tuple(graph.cells), "different observation")
    model = b.projection()
    estimated = [(i, v) for i, v in enumerate(model) if cells[i] is None and v is not None]
    wrong = [i for i, v in estimated if truth[i] != v]
    decision = stop.reason
    if decision in ("predicted", "observed"):
        ensure(None not in model, "unfinished result")
    elif decision == "rejected":
        ensure(not b.candidates, "false rejection")
    else:
        ensure(decision in ("no_frontier", "budget") and None in model, "wrong stop")
    reference_table = None
    if reference:
        probe = Map(here)
        for c in calls[:4]:
            probe.cells[c.origin * 4 + c.key] = c.observed
            probe.here = c.observed
        reference_table = oracle.exhaustive(translate(bank, probe))
    extra = []
    if wrong and name == "elbow" and decision == "predicted":
        for _ in range(6):
            test = survey(bank, graph, toy.press, BUDGET, verify=True)
            extra.extend(test.contacts)
            if test.reason == "rejected":
                break
        ensure(
            test.reason == "rejected" and extra[-1].surprise and not any(t.surprise for t in extra[:-1]),
            "missed conflict",
        )
        oracle.verify(calls + extra, here, truth)
    return dict(
        origin=here,
        calls=calls,
        decision=decision,
        estimates=estimated,
        wrong=wrong,
        observed=CAPACITY - cells.count(None),
        candidates=b.count,
        families=b.families,
        reference=reference_table,
        extra=extra,
    )


def replay(state, room, belief, words, avoid, row, bank):
    chamber = state.rooms[room]
    proposal = decide(belief, words, avoid)
    path = proposal.conditional.path
    old = proposal.measured.path
    feasible = row[1]
    ensure(
        row[0] == avoid and row[2] == bool(old) and (old is None or old.keys == tuple(row[5])),
        "different original",
    )
    picked = proposal.active
    out = dict(
        feasible=feasible, known=old is not None, possible=path is not None, used=picked is not None
    )
    if path is not None:
        ensure(feasible, "hypothetical route cannot exist")
        seen = play_oracle.follow(play_oracle.edges(chamber.toy), chamber.graph.here, path.keys)
        ensure(seen == path.states and avoid not in seen, "bad forecast")
        out.update(hypothetical=path.keys, cited=proposal.borrowed)
    ensure(
        (not old or picked == proposal.measured) and (avoid is None or bool(picked) == bool(old)),
        "authority changed",
    )
    if old or not picked:
        return out
    ensure(feasible and avoid is None and proposal.borrowed, "did not use new information")
    exact = deepcopy(chamber)
    result = enact(bank, exact.graph, exact.toy.press, proposal)
    ensure(
        result.reason == "done"
        and seen == tuple([chamber.graph.here] + [r.observed for r in result.contacts]),
        "bad inferred trial",
    )
    out["trial"] = result.contacts
    first = proposal.borrowed[0]
    altered = deepcopy(chamber)
    changed = 4 * path.states[first - 1] + path.keys[first - 1]
    values = list(play_oracle.edges(altered.toy))
    values[changed] = (values[changed] + 1) % 8

    def press(k):
        return values[4 * altered.graph.here + k]

    broken = enact(bank, altered.graph, press, proposal)
    ensure(
        broken.reason == "rejected"
        and len(broken.contacts) == first
        and broken.contacts[-1].surprise
        and not broken.belief.count,
        "wrong reaction to conflicting intervention",
    )
    out["fault"] = broken.contacts
    return out


def backtest(raw, bank):
    result = {}
    for stage in prev.ACTIONS:
        state = Life.read(raw["snapshots"][stage])
        stage_result = {}
        for room in ROOMS:
            b = translate(bank, state.rooms[room].graph)
            actual = play_oracle.edges(state.rooms[room].toy)
            ensure(
                b.count and all(a is None or a == v for a, v in zip(b.projection(), actual, strict=True)),
                "unexpected relationship",
            )
            stored = raw["routes"][stage][room]["rows"]
            rows = []
            for i, (_, truth, answer, *_) in enumerate(q for q in raw["answers"] if q[1]):
                ensure(truth == answer, "changed phrase")
                for j, avoid in enumerate((None, i % 8)):
                    rows.append(replay(state, room, b, tuple(answer), avoid, stored[2 * i + j], bank))
            stage_result[room] = dict(candidates=b.count, projection=b.projection(), rows=rows)
        result[stage] = stage_result
    return result


def calculate(source):
    base, grown, stages = learn()
    banks = {"initial": base.bank, "grown": grown.bank}
    cases = []
    for name in KIND:
        for seed in SEEDS:
            direct = Walk.train(name, seed)
            truth = oracle.hidden(Rig.make(name, seed))
            _, plain = oracle.verify(direct.contacts, direct.initial, truth)
            ensure(plain == truth, "incorrect reference")
            tests = {}
            for phase, book in banks.items():
                for active in (False, True):
                    ref = seed in SEEDS[:2] and phase == "initial" and active
                    tests[phase + "-" + ("active" if active else "nearest")] = examine(
                        book, name, seed, active, ref
                    )
            cases.append(dict(design=name, seed=seed, truth=truth, observed=direct.pack(), tests=tests))
        print("checked", name, flush=True)
    with lzma.open(source / "trace.xz") as f:
        raw = json.load(f)
    history = backtest(raw, base.bank)
    print("checked previous cases", flush=True)
    return prev.frozen(dict(library=grown.pack(), stages=stages, cases=cases, old=history))


def aggregate(raw):
    members, opened, retired = raw["library"]
    ensure(len(members) == 5 and opened is None and retired == 0, "wrong library")
    costs = [len(x[3]) for x in members]
    result = dict(training=costs, initial=sum(costs[:3]), total=sum(costs), groups={}, trials={}, full={})
    counters = defaultdict(Counter)
    reference = 0
    ensure(
        [(x["design"], x["seed"]) for x in raw["cases"]] == [(n, s) for n in KIND for s in SEEDS],
        "missing tests",
    )
    for item in raw["cases"]:
        name = item["design"]
        k = len(item["observed"][3])
        result["full"][name] = result["full"].get(name, 0) + k
        for arm, stamp in item["tests"].items():
            status = stamp["decision"]
            size = len(stamp["calls"])
            complete = status in ("observed", "predicted")
            success = complete and not stamp["wrong"]
            failed = complete and not success
            verify = len(stamp["extra"])
            reference += int(stamp["reference"] is not None)
            group = counters[arm + "-" + name]
            group.update(
                dict(
                    n=1,
                    observed=stamp["observed"],
                    keys=size,
                    guessed=len(stamp["estimates"]),
                    wrong_cells=len(stamp["wrong"]),
                    correct=int(success),
                    false=int(failed),
                    rejected=int(status == "rejected"),
                    unclear=int(not complete and status != "rejected"),
                    extra=verify,
                    checked=int(verify > 0),
                    predictions=int(status == "predicted"),
                    direct=int(status == "observed"),
                    saved=k - size if success else 0,
                    **{str(c): int(success and size <= c) for c in CUTS},
                )
            )
            group["latest"] = max(group["latest"], size)
            group["latest_conflict"] = max(group["latest_conflict"], verify)
    result["groups"] = {k: dict(v) for k, v in counters.items()}
    result["reference"] = reference
    for name, part in raw["old"].items():
        for room, entry in part.items():
            for j, tag in enumerate(("free", "avoid")):
                test = entry["rows"][j::2]
                counts = {
                    key: sum(x[key] for x in test) for key in ("known", "feasible", "possible", "used")
                }
                result["trials"][name + "-" + room + "-" + tag] = dict(
                    **counts,
                    n=len(test),
                    steps=sum(len(x.get("trial", [])) for x in test),
                    faults=sum("fault" in x for x in test),
                    halted=sum(len(x.get("fault", [])) for x in test),
                )
    return result


def audit(doc, prior, path=None, source=None, *, replay=False):
    ensure(
        doc["schema"] == SCHEMA and doc["files"] == sources() and doc["source"] == prior["trace"],
        "changed study",
    )
    a = doc["result"]
    ensure(
        len(a["training"]) == 5
        and 32 <= min(a["training"]) <= max(a["training"]) <= 128
        and a["initial"] == sum(a["training"][:3])
        and a["total"] == sum(a["training"])
        and a["reference"] == 10,
        "wrong training costs",
    )
    ensure(
        set(a["groups"])
        == {f"{b}-{p}-{n}" for b in ("initial", "grown") for p in ("active", "nearest") for n in KIND},
        "wrong groups",
    )
    for arm, d in a["groups"].items():
        ensure(
            d["n"] == len(SEEDS) == d["correct"] + d["false"] + d["rejected"] + d["unclear"]
            and d["predictions"] + d["direct"] == d["correct"] + d["false"]
            and 0 <= d["wrong_cells"] <= d["guessed"] <= 32 * d["n"]
            and d["latest"] <= 48
            and [d[str(c)] for c in CUTS] == sorted(d[str(c)] for c in CUTS)
            and d["48"] == d["correct"]
            and d["checked"] <= d["false"],
            "impossible totals",
        )
        if arm.startswith("grown") or arm.rsplit("-", 1)[1] in ROOMS:
            ensure(not d["rejected"] and not d["wrong_cells"], "invalid agreement in known world")
    trials = a["trials"]
    ensure(len(trials) == 12, "missing rehearsal")
    for key, d in trials.items():
        stage, room, mode = key.split("-")
        base = prior["result"]["routes"][stage][room][mode]
        ensure(
            d["n"] == 276
            and d["known"] == base["ready"]
            and d["feasible"] == base["feasible"]
            and d["known"] <= d["used"] <= d["possible"] <= d["feasible"] <= 276
            and d["faults"] == d["used"] - d["known"]
            and d["faults"] <= d["halted"] <= d["steps"] <= 24 * d["faults"]
            and (mode == "free" or d["used"] == d["known"]),
            "impossible route",
        )
    if path:
        log = path / "trace.xz"
        ensure(
            digest(log) == doc["trace"] and digest(source / "trace.xz") == doc["source"],
            "changed actions",
        )
        with lzma.open(log) as f:
            raw = json.load(f)
        ensure(aggregate(raw) == a, "changed results")
        if replay:
            ensure(calculate(source) == raw, "different actions")


def run(source, folder):
    folder.mkdir(mode=0o700)
    raw = calculate(source)
    log = folder / "trace.xz"
    with lzma.open(log, "xb", preset=2) as f:
        f.write(
            json.dumps(
                raw, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
            ).encode()
        )
    doc = dict(
        schema=SCHEMA,
        files=sources(),
        source=digest(source / "trace.xz"),
        trace=digest(log),
        result=aggregate(raw),
    )
    audit(doc, json.loads((source / "report.json").read_bytes()), folder, source)
    write(folder / "report.json", doc)
    print(doc["trace"], doc["result"]["training"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    run(args.source, args.folder)
