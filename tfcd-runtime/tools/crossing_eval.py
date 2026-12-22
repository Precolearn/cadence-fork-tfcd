"""Independent instruction, evidence, constraint, and change-of-mechanism checks."""

import argparse
import json
import zlib
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import crossing_reference as ref

from tfcd.artifacts import digest, write
from tfcd.circuit_lesson import SIM, Fieldbook
from tfcd.crossing import Interpreter, work
from tfcd.experience import tape
from tfcd.intervention import Interventions
from tfcd.journal import _read, initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.light_route import Boundary, execute, plan
from tfcd.living import Life
from tfcd.patterns import POSITIONS, SHAPES
from tfcd.recall import Index, observed
from tfcd.trace import ensure
from tfcd.utter_cli import interact, teach
from tfcd.utterance import Workbook

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "tfcd.crossing.study.v1"
SOURCES = (
    "research/CROSSING_PROTOCOL.md",
    "tools/crossing_eval.py",
    "tools/crossing_reference.py",
    "tools/circuit_reference.py",
)
MODULES = (
    "light_route",
    "crossing",
    "cross_room",
    "circuits",
    "circuit_lesson",
    "joint_rules",
    "patterns",
    "motifs",
    "living",
    "utterance",
    "utter_room",
    "utter_tutor",
    "utter_view",
    "constructions",
    "recall",
    "experience",
    "intervals",
)


def seal():
    return {p: digest(ROOT / p) for p in [*SOURCES, *("src/tfcd/" + s + ".py" for s in MODULES)]}


def ordered(seq, reverse):
    return reversed(seq) if reverse else iter(seq)


def filename(group):
    return "panel-" + "-".join(map(str, group)) + ".z"


def packet(p):
    s = p.common.first
    return p.decision, p.cost, p.common.total, p.feasible, s.keys if s else (), s.states if s else ()


def compute(group):
    raw = bytearray()
    counts = {k: Counter() for k in ref.BLOCKS}
    for part, words, condition in ref.queries():
        r = plan(group, words, Boundary(*condition))
        raw.extend(ref.encode(group, packet(r)))
        t = counts[part]
        t[r.decision] += 1
        t["options"] += r.common.total
        t["cases"] += 1
    return zlib.compress(raw, 6), {k: dict(v) for k, v in counts.items()}


def materials():
    return {"movement": tape("movement"), "electric": tape("electric")[:36000]}


def readings():
    # Name the first six newly confirmed, distinct orders per source. No knowledge of route feasibility.
    a = Life.create()
    vocab = {}
    for kind, data in materials().items():
        if a.study.kind != kind:
            a.next_domain()
        n = 0
        for value in data:
            a.clock += 1
            signal = a.witness(value)
            if not signal or n >= 6:
                continue
            for r in sorted((q.name for q in signal.changes if q.event == "enabled"), key=POSITIONS.get):
                if n == 6 or r in vocab.values():
                    continue
                term = ref.LABELS[len(vocab)]
                a.remember(term, r)
                ensure(
                    a.named[term].kind == kind and a.named[term].at == a.study.cursor, "incorrect source"
                )
                vocab[term] = r
                n += 1
    ensure(Life.read(a.pack()).pack() == a.pack(), "archive lost a label")
    return a, vocab


@contextmanager
def classroom(seed):
    # Reproducible simulation only. Production uses fresh operating system entropy.
    with (
        TemporaryDirectory() as tmp,
        patch("tfcd.continuity.Interventions", partial(Interventions, randomize=False)),
    ):
        store = Path(tmp) / "lab"
        initialize(store)
        with journal(store) as j:
            yield Lab(j, seed)


def teachers():
    with classroom(200) as a:
        teach(a, 64)
        base = a.mind.writing
        ensure(len(base.lessons) >= 4 and Mind.recover(a.owner).writing == base, "missing basic examples")
    result = {"base": base, "nouns": Workbook(base.lessons[:4]), "empty": Workbook()}
    for mode in ("opaque", "switch"):
        with classroom(200) as b:
            for p in base.lessons:
                text = ref.new_spelling(p.text, mode)
                interact(b, "track", text, p.actual)
                ok = b.mind.writing.lessons[-1]
                ensure(
                    ok.role == "personal" and ok.text == text and ok.actual == p.actual,
                    "unconfirmed lesson",
                )
            result[mode] = Mind.recover(b.owner).writing
    return result


def scenes():
    s = Fieldbook()
    while not s.bench.reasoning.options() and s.view(SIM).rounds < 512:
        s.advance(SIM, 32, True)
    prior = deepcopy(s)
    bench = s.bench
    bench.attempt(None, s.view(SIM).rounds)
    ensure(
        prior.bench.reasoning.options() == (6, 22, 38) and bench.reasoning.options() == (38,),
        "incorrect evidence",
    )
    return prior, s


def test_course(reverse):
    state, vocab = readings()
    books = teachers()
    prior, light = scenes()
    index = {k: Index.build(observed(e)) for k, e in state.streams.items()}
    prompts = list(ref.asks(vocab))
    archive = dict(
        words=[[k, v.pack()] for k, v in state.named.items()],
        labels=vocab,
        exposure={k: [state.streams[k].cursor, len(v.events)] for k, v in index.items()},
        teachers={k: {p.text: p.actual for p in b.lessons} for k, b in books.items()},
        demonstrations={k: [p.pack() for p in b.lessons] for k, b in books.items()},
        matches={},
        tests={},
        before=prior.pack(),
        after=light.pack(),
    )
    for base, words in ordered(prompts, reverse):
        archive["matches"][base] = {k: list(v.locate(words)) for k, v in index.items()}
    for mode in ordered(ref.TEACHERS, reverse):
        engine = Interpreter(books[mode], state)
        records = {}
        for base, truth in ordered(prompts, reverse):
            q = ref.new_spelling(base, mode)
            result, _ = engine.understand(q)
            row = records[base] = dict(text=q, status=result.status, decoded=list(result.words))
            if result.words != truth:
                continue
            before = work(result, prior, Boundary())
            after = work(result, light, Boundary())
            row.update(before=ref.wire(packet(before.proposal)), after=ref.wire(packet(after.proposal)))
            route = after.proposal.common.first
            if not route:
                continue
            envs = [("experiment", light.bench.mechanism)]
            if mode == "base":
                for op in ("redirect", "reverse"):
                    changed = deepcopy(light.bench)
                    changed.change(op)
                    envs.append((op, changed.mechanism))
            for name, true_model in envs:
                outcome = execute(true_model, route)
                row[name] = [outcome.status, list(outcome.states)]
        archive["tests"][mode] = records
    return json.loads(json.dumps(archive))


def session(seed, reset):
    with classroom(seed) as a:
        owner = a.owner
        original = owner._commit
        events = []
        peak = 0
        commits = 0
        restarts = 0
        steps = 0

        def verified(item, hook):
            nonlocal peak, commits
            answer = original(item, hook)
            disk = _read(owner._fd)
            ensure(
                item == disk and (not item.data or Mind.recover(owner).pack() == disk.data),
                "recovery changed bytes",
            )
            commits += 1
            peak = max(peak, len(item.data))
            return answer

        def send(op, **options):
            nonlocal a, steps, restarts
            row = a.apply(dict(action="home", op=op, sha256=owner.current.digest, **options))
            ensure(
                row["sha256"] == owner.current.digest and not row["physical_authority"],
                "unexpected control",
            )
            event = row["event"] or {}
            record = dict(
                stage=stage,
                op=op,
                action=event.get("action", "plan"),
                tick=owner.current.tick,
                saved=owner.current.digest,
            )
            if row["report"]:
                record.update(query=row["report"]["query"], status=row["report"]["status"])
            if record["action"] == "run":
                episode = a.mind.retained().episodes[-1]
                record.update(
                    words=list(episode.phrase.words),
                    actors=list(episode.evidence.arm.options()),
                    keys=list(episode.path.keys),
                    predicted=list(episode.path.states),
                    actual=list(episode.actual.states),
                    outcome=episode.actual.status,
                )
            events.append(record)
            if op == "step":
                steps += 1
                if reset and not steps % 8:
                    restarts += 1
                    a = Lab(owner, seed)
                    ensure(a.mind.trial_budget == 0, "restored stale track permission")
            return row

        with patch.object(owner, "_commit", verified):
            for stage in ("initial", "redirect", "reverse"):
                if stage != "initial":
                    prior = events[-1]
                    if prior.get("outcome") != "done":
                        break
                    send(stage)
                    case = {"text": prior["query"], "edge": list(ref.BOUNDED)}
                    view = send("plan", **case)["report"]
                    if "token" not in view:
                        break
                    send("test", token=view["token"])
                    if events[-1]["outcome"] != "done":
                        refused = send("plan", **case)["report"]
                        ensure(refused["status"] == "stale" and "token" not in refused, "stale retry")
                        send("verify")
                for _ in range(64):
                    x = send("step")
                    if x["event"]["action"] == "run" or x["home"]["next"]["terminal"]:
                        break
        stats = x["home"]["light"]
        ensure(commits == owner.current.generation, "missed write")
        return dict(
            events=events,
            peak=peak,
            commits=commits,
            reloads=restarts,
            tests=stats["trials"],
            pulses=stats["presses"],
            sensing=stats["reads"],
        )


def session_trials(reverse):
    return {
        f"{k}/{s}": session(s, k == "reload")
        for s in ordered(list(range(200, 220)), reverse)
        for k in ("continuous", "reload")
    }


def blob(out, key, value):
    path = out / (key + ".json.z")
    text = json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()
    path.write_bytes(zlib.compress(text, 6))
    return digest(path)


def load_blob(out, key, expected):
    path = out / (key + ".json.z")
    ensure(digest(path) == expected, "different archive " + key)
    return json.loads(zlib.decompress(path.read_bytes()))


def summary(data):
    return {k: data[k] for k in ("words", "labels", "exposure", "teachers")}


def scores(data, check=False):
    events = {k: ref.confirm(v) for k, v in materials().items()}
    ensure(
        data["exposure"] == {k: [len(b), len(events[k])] for k, b in materials().items()},
        "wrong prefixes",
    )
    return ref.mark_routes(data, events, check)


def audit(doc, folder=None, *, independent=False):
    ensure(doc["schema"] == SCHEMA and doc["sources"] == seal(), "changed crossing study")
    ensure(SHAPES == ref.WORDS and len(ref.FAMILIES) == 62, "changed problem")
    ensure(set(doc["routes"]) == {filename(f) for f in ref.FAMILIES}, "incomplete archive")
    ensure(doc["counts"] == ref.group(v["counts"] for v in doc["routes"].values()), "wrong totals")
    n = len(doc["course"]["words"])
    tests = 3 * n + 6 * n * (n - 1)
    expected = dict(
        one=len(SHAPES), two=len(ref.SHORT) ** 2, edges=len(ref.FOCUS) * 4 * 27**2, budget=len(ref.FOCUS)
    )
    for key, k in expected.items():
        block = doc["counts"][key]
        ensure(
            block["cases"] == len(ref.FAMILIES) * k
            and sum(block.get(m, 0) for m in ref.DECISIONS) == block["cases"],
            "route count",
        )
    ensure(sum(doc["language"]["exposure"].values()) == tests, "wrong number of memories")
    for k in ref.TEACHERS:
        p = doc["language"][k]
        ensure(
            p["sentences"] == tests == sum(p.get(m, 0) for m in ("correct", "unknown", "different")),
            "course count",
        )
    for k in ("continuous", "reload"):
        s = doc["practice"][k]
        ensure(
            s["sessions"] == 20
            and 0 < s["new_bytes_max"] < 262144
            and all(
                s.get(m + "_completed", 0) + s.get(m + "_unresolved", 0) == 20
                for m in ("initial", "redirect", "reverse")
            ),
            "policy trials",
        )
    if not folder:
        return
    ensure(json.loads((folder / "report.json").read_bytes()) == doc, "changed crossing record")
    for family in ref.FAMILIES:
        fname = filename(family)
        p = doc["routes"][fname]
        file = folder / fname
        ensure(p["sha256"] == digest(file), "damaged panel archive")
        if independent:
            ensure(p["counts"] == ref.route_audit(file.read_bytes(), family), "reference disagrees")
    data = load_blob(folder, "meanings", doc["meanings"])
    sessions = load_blob(folder, "policy", doc["policy"])
    ensure(
        summary(data) == doc["course"] and scores(data, independent) == doc["language"],
        "meaning mismatch",
    )
    ensure(ref.sessions(sessions) == doc["practice"], "session mismatch")
    if independent:
        ensure(data == test_course(False), "lesson replay changed")
        ensure(sessions == session_trials(False), "policy replay changed")


def study(out, reverse):
    out.mkdir(mode=0o700)
    ensure(SHAPES == ref.WORDS and len(ref.FAMILIES) == 62, "inconsistent coverage")
    sources = seal()
    tables = {}
    for i, family in enumerate(ordered(ref.FAMILIES, reverse), 1):
        content, tally = compute(family)
        name = filename(family)
        (out / name).write_bytes(content)
        tables[name] = dict(counts=tally, sha256=digest(out / name))
        if i % 10 == 0:
            print(i, "groups", flush=True)
    counts = ref.group(v["counts"] for v in tables.values())
    print("enumeration", counts, flush=True)
    data = test_course(reverse)
    language = scores(data)
    print("orders", data["words"], "course", language, flush=True)
    sessions = session_trials(reverse)
    practice = ref.sessions(sessions)
    print("practice", practice, flush=True)
    result = dict(
        schema=SCHEMA,
        sources=sources,
        routes=tables,
        counts=counts,
        meanings=blob(out, "meanings", data),
        policy=blob(out, "policy", sessions),
        course=summary(data),
        language=language,
        practice=practice,
    )
    audit(result)
    write(out / "report.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    op = p.add_mutually_exclusive_group()
    op.add_argument("--audit", action="store_true")
    op.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.audit:
        audit(json.loads((args.out / "report.json").read_bytes()), args.out, independent=True)
        print("verified proposals, instructions, actual histories and recovery")
    else:
        study(args.out, args.reverse)
