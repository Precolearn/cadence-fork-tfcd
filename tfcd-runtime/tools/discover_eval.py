"""Learn a small set of held-out motion names by picking 19 of 190 examples."""

import argparse
import json
import shutil
from collections import Counter, deque
from pathlib import Path
from zipfile import ZipFile

import delta_eval as delta
import familiar_ref as ref
import natural_source as ns
import numpy as np
from field_eval import LABELS, SHA
from stream_eval import signals

from tfcd.artifacts import digest
from tfcd.field import encode
from tfcd.grounding import describe
from tfcd.journal import Record, initialize, journal
from tfcd.live import Live
from tfcd.pulse import Memory, excerpt
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "research/FAMILIAR_PROTOCOL.md"
METHODS = ("start", "active", "uniform", "discover")
NAMES = {w: i for i, w in enumerate(LABELS)} | {None: -1}
EXAMPLES = [c * 60 + i for c in range(19) for i in range(12)]
TEST = [c * 60 + i for c in range(19) for i in range(30, 60)]


def schedule(p, f):
    unknown = set(np.random.default_rng([15049, p]).permutation(19)[f::4].tolist())
    initial = [j for j in EXAMPLES if j % 60 < 2 and j // 60 not in unknown]
    pool = [j for j in EXAMPLES if j % 60 >= 2]
    groups = np.random.default_rng([15121, p, f]).permutation(pool).reshape(19, 10).tolist()
    pairs = (
        np.random.default_rng([15401, p, f]).permutation(np.array(TEST).reshape(-1, 2)).ravel().tolist()
    )
    return unknown, initial, groups, pairs


def material(values):
    payload = bytearray()
    for i in EXAMPLES + TEST:
        view = values[i].reshape(125, 3, 3)
        payload.extend(
            np.stack([excerpt(block) for block in view.reshape(5, 25, 3, 3)]).astype("<i2").tobytes()
        )
        if i % 60 < 12:
            payload.extend(
                np.stack([encode(describe(view[:, k], native=True)) for k in range(3)])
                .astype("<f4")
                .tobytes()
            )
    return ns.pack(payload)


def extract(encoded):
    result = {}
    raw = ns.unpack(encoded, len(EXAMPLES) * delta.STEP_SIZE + len(TEST) * delta.BODY_SIZE)
    at = 0
    for j in EXAMPLES + TEST:
        code = np.frombuffer(raw, "<i2", 180, at).reshape(5, 36)
        ensure(code.min() >= -1280 and code.max() <= 1280, "bad short values")
        at += delta.BODY_SIZE
        row = None
        if j % 60 < 12:
            row = np.frombuffer(raw, "<f4", 141, at).reshape(3, 47).astype(np.float64)
            at += 564
        result[j] = code, row
    ensure(at == len(raw), "wrong sequence length")
    return result


def teach_initial(folder, values, initial):
    initialize(folder)
    memory = Memory()
    with journal(folder) as tape:
        for i in initial:
            memory.teach(LABELS[i // 60], values[i].reshape(125, 3, 3))
            tape.publish(memory.book.lessons, memory.pack())
        return tape.current.digest


def feed(reader, input_rows, i):
    for k, v in enumerate(input_rows.tolist()):
        event = reader.accept(dict(at_ns=(i * 125 + k) * 40000000, torso=v[:3], arm=v[3:6], leg=v[6:]))
    ensure(event["clip"] == 5 * (i + 1), "wrong number of observations")
    return event


def attempt(p, f, task, path, values, groups, tests, features):
    history = []
    with journal(path) as tape:
        start = tape.current.digest
        if task != "start":
            reader = Live(
                tape,
                learn=True,
                incremental=True,
                familiar=True,
                discover=task == "discover",
                uniform=[15241, p, f] if task == "uniform" else None,
            )
            for i, group in enumerate(groups):
                for j, clip in enumerate(group):
                    step = feed(reader, values[clip], 10 * i + j)
                    ensure(("question" in step) == (j == 9), "incorrect teaching time")
                q = step["question"]
                pos = q["choice"]
                ensure(
                    q["end_ns"] == ((10 * i + pos + 1) * 125 - 1) * 40000000,
                    "question selected outside group",
                )
                selected = group[pos]
                done = reader.accept(dict(answer=q["token"], word=LABELS[selected // 60]))
                history.append([selected, done["sha256"], q.get("coverage_gain")])
        end = tape.current.digest
    packed = bytearray()
    with journal(path) as tape:
        reader = Live(tape, incremental=True, familiar=True)
        oracle = ref.Replay(Memory.load(tape))
        for j, i in enumerate(tests):
            vote = feed(reader, values[i], j)
            expected = oracle.result(features[i][0])
            ref.compare(vote, expected)
            packed.extend(ref.letter(vote["familiarity"], NAMES))
        ensure(end == tape.current.digest and not reader.learn, "testing modified the memory")
    return dict(initial=start, answers=history, final=end, votes=ns.pack(packed))


def audit_one(task, p, f, trial, plan, features, folder):
    unknown, initial, groups, tests = plan
    bank = Memory()
    receipt = Record(0, 0, 0, bytes(32), b"")
    for i in initial:
        receipt = delta.update(bank, receipt, LABELS[i // 60], features[i])
    ensure(receipt.digest == trial["initial"], "wrong initial memory")
    added = set()
    counts = Counter(questions=0, first_five=0, discovered=0)
    rng = np.random.default_rng([15241, p, f])
    recent = deque(maxlen=40)
    for positions, answer in zip(groups if task != "start" else [], trial["answers"], strict=True):
        recorded, checksum, gains = answer
        expected = None
        if task == "discover":
            codes = np.stack([features[j][0] for j in positions])
            k, expected = ref.Replay(bank).choose(codes, recent)
        elif task == "uniform":
            k = int(rng.integers(10))
        else:
            k = bank.book.select(np.stack([features[j][1][0] for j in positions])).index
        i = positions[k]
        ensure(recorded == i and gains == expected, "different exploration or gain")
        receipt = delta.update(bank, receipt, LABELS[i // 60], features[i])
        ensure(receipt.digest == checksum, "different memory after label")
        if i // 60 in unknown:
            added.add(i // 60)
        counts["questions"] += 1
        if counts["questions"] == 5:
            counts["first_five"] = len(added)
    counts["discovered"] = len(added)
    ensure(receipt.digest == trial["final"], "learned memory mismatch")
    if folder:
        raw = (folder / task / "state").read_bytes()
        ensure(Record.decode(raw) == receipt, "changed stored state")
    oracle = ref.Replay(bank)
    packed = ns.unpack(trial["votes"], len(tests) * 3)
    votes = []
    for j, i in enumerate(tests):
        outcome = oracle.result(features[i][0])
        ensure(ref.letter(outcome, NAMES) == packed[3 * j : 3 * j + 3], "incorrect match")
        a = NAMES[outcome["primary"]]
        b = a if outcome["reason"] == "supported" else -1
        ensure(a < 0 or a not in unknown or a in added, "recognition of unlearned name")
        votes.append((a, b))
    return votes, counts


def score(series, old, unknown, tests):
    scores = {}
    for j, mode in enumerate(("one", "five")):
        row = Counter(
            {
                f"{subset}_{result}": 0
                for subset in ("old", "new")
                for result in ("right", "wrong", "silent")
            }
        )
        row.update(dict(old_lost_wrong=0, old_lost_silent=0, old_gained=0))
        for i, a, b in zip(tests, old, series, strict=True):
            k = i // 60
            status = "old" if k not in unknown else "new"
            reply = b[j]
            outcome = "silent" if reply == -1 else "right" if reply == k else "wrong"
            row[f"{status}_{outcome}"] += 1
            if status == "old":
                if a[j] == k and reply != k:
                    row["old_lost_" + outcome] += 1
                row["old_gained"] += int(a[j] != k and reply == k)
        scores[mode] = dict(row)
    return scores


def heading():
    return dict(
        schema="tfcd.discovery.v1",
        protocol=digest(PROTOCOL),
        dataset=SHA,
        physical_authority=False,
        real_time=False,
    )


def recompute(doc, folder=None):
    ensure(doc["header"] == heading() and len(doc["people"]) == 8, "wrong discovery experiment")
    summary = {k: {v: Counter() for v in ("teaching", "one", "five")} for k in METHODS}
    details = []
    for p, item in enumerate(doc["people"]):
        ensure(item["person"] == p + 1 and len(item["folds"]) == 4, "missing user")
        features = extract(item["examples"])
        for f, part in enumerate(item["folds"]):
            plan = schedule(p, f)
            ensure(set(part) == set(METHODS), "wrong experimental group")
            scores = {}
            path = folder / str(p + 1) / str(f) if folder else None
            for mode in METHODS:
                predictions, counts = audit_one(mode, p, f, part[mode], plan, features, path)
                if mode == "start":
                    original = predictions
                values = score(predictions, original, plan[0], plan[3])
                scores[mode] = dict(teaching=dict(counts), **values)
                for category, q in scores[mode].items():
                    summary[mode][category].update(q)
            details.append(dict(person=p + 1, fold=f, unknown=sorted(plan[0]), scores=scores))
    return dict(totals={k: {v: dict(t) for v, t in d.items()} for k, d in summary.items()}, folds=details)


def audit(doc, folder=None):
    ensure(doc["summary"] == recompute(doc, folder), "incorrect discovery results")


def trial(source, root):
    ensure(digest(source) == SHA, "different DSADS")
    root.mkdir(mode=0o700)
    people = []
    with ZipFile(source) as z:
        for p in range(8):
            x = signals(z, p)
            encoded = material(x)
            features = extract(encoded)
            record = dict(person=p + 1, examples=encoded, folds=[])
            for f in range(4):
                path = root / str(p + 1) / str(f)
                path.mkdir(parents=True, mode=0o700)
                _, initial, groups, tests = schedule(p, f)
                revision = teach_initial(path / "source", x, initial)
                states = {}
                for mode in METHODS:
                    dest = shutil.copytree(path / "source", path / mode)
                    states[mode] = attempt(p, f, mode, dest, x, groups, tests, features)
                    ensure(states[mode]["initial"] == revision, "changed initial memory")
                record["folds"].append(states)
                print("complete", p + 1, f, flush=True)
            people.append(record)
    doc = dict(header=heading(), people=people)
    doc["summary"] = recompute(doc, root)
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dsads", type=Path)
    p.add_argument("--archive", type=Path, required=True)
    args = p.parse_args()
    doc = trial(args.dsads, args.archive)
    with (args.archive / "discover.json").open("x", encoding="utf8") as f:
        print(json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")), file=f)
    print(doc["summary"]["totals"])
