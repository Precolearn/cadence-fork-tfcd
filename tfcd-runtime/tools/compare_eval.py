"""Ask comparison questions on the body. Test on another limb and separate physical recordings."""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import dynamics_eval
import numpy as np
import trust_eval
from field_eval import SHA
from natural_source import pack, unpack
from stream_eval import signals

from tfcd.artifacts import digest
from tfcd.compare_lab import accelerations
from tfcd.comparisons import ANSWERS, N_RULES, Belief, Comparisons, Deck, Pair, Topic, card
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "research/COMPARE_PROTOCOL.md"
FILESET = {**dynamics_eval.FILES, **trust_eval.CIRCUITS}
PLANTS = ("tanks", "position", "multisine", "arrow", "wh")
SOURCES = ("leg", *PLANTS)
TASKS = tuple(
    [f"{policy}-{faults}" for faults in range(3) for policy in ("active", "uniform", "matched")]
    + ["unrepresented"]
)
RULES = 68
MAX_ASK = 12
STEP = 25


def independent(x):
    # Independent agreement program for the teacher and evaluator. Python ints keep variance exact.
    def view(v):
        delta = [v[j] - v[j - 1] for j in range(1, len(v))]
        dif = [abs(a - b) for a, b in zip(delta[1:], delta[:-1], strict=True)]
        result = sorted(v)
        return [
            sum(v),
            result[-1],
            result[0],
            result[-1] - result[0],
            sum(delta),
            sum(map(abs, delta)),
            max(map(abs, delta)),
            sum(dif),
        ]

    mid = len(x) // 2
    last = view(x[len(x) - mid :])
    first = view(x[:mid])
    score = view(x) + first + last + [last[i] - first[i] for i in range(8)]
    diff = [x[j] - x[j - 1] for j in range(1, len(x))]
    extra = [
        sorted(x)[mid],
        len(x) * sum(v * v for v in x) - sum(x) ** 2,
        max(map(abs, x)),
        sum(a * b < 0 for a, b in zip(diff[1:], diff[:-1], strict=True)),
    ]
    return [a for n in score for a in (n, -n)] + extra


def votes(pairs):
    result = []
    for pair in pairs:
        left, right = map(independent, (pair.left, pair.right))
        actual = pair.votes
        reference = [1 if x > y else 2 if x < y else 0 for x, y in zip(left, right, strict=True)]
        ensure(
            [sum(1 << k for k, y in enumerate(reference[:64]) if y == a) for a in range(3)]
            == list(actual),
            "wrong rule program",
        )
        result.append(reference)
    return np.asarray(result, dtype=np.uint8)


def tests(p, leg):
    z = leg[p % 8]
    pairs = [Pair(card(a), card(b)) for a, b in itertools.combinations(z, 2)]
    ensure(len(pairs) == 171, "bad leg count")
    return pairs


def inputs(dsads, folder):
    with ZipFile(dsads) as archive:
        train = []
        legs = []
        for p in range(8):
            raw = signals(archive, p)
            train.append(accelerations(raw[::60, :, :3], 5))
            legs.append(accelerations(raw[59::60, :, 6:], 5))
    devices = {}
    counter = []
    for key, (_, hold) in trust_eval.datasets(folder).items():
        x = hold[:, 1]
        start = [i * (len(x) - STEP) // 39 for i in range(40)]
        ensure(min(np.diff(start)) >= STEP and start[-1] + STEP == len(x), "overlapping transfer samples")
        values = [card(np.rint(x[i : i + STEP] * 1e6).astype(np.int64).tolist()) for i in start]
        pairs = [Pair(a, b) for a, b in zip(values[::2], values[1::2], strict=True)]
        counter.extend(Pair(a, a[::-1]) for a in values)
        devices[key] = dict(
            starts=start, output=dynamics_eval.fingerprint(hold), labels=pack(votes(pairs).tobytes())
        )
        yield key, pairs
    yield "reverse", counter
    yield "data", dict(train=train, legs=legs, devices=devices, reverse=pack(votes(counter).tobytes()))


def decode(text, n):
    data = np.frombuffer(unpack(text, n * RULES), dtype=np.uint8).reshape(n, RULES)
    ensure(
        np.all(data <= 2) and np.all(data[:, 1:N_RULES:2] == np.choose(data[:, 0:N_RULES:2], [0, 2, 1])),
        "bad ternary labels",
    )
    return data


def respond(expected):
    return 2 if expected == 1 else 1


def codes_within(errors, limit):
    return sum(1 << i for i in range(N_RULES) if errors[i] <= limit)


def learn(deck, reference, p, target, task, cap=MAX_ASK):
    uniform = task.startswith(("uniform", "matched"))
    lies = 0 if task == "unrepresented" else int(task[-1])
    rng = np.random.default_rng(np.random.SeedSequence([41319, p, target, lies]))
    asked = []
    seen = set()
    state = Belief()
    mistakes = np.zeros(N_RULES, dtype=np.int32)
    for turn in range(cap):
        if state.n <= 1:
            break
        if uniform:
            candidates = [
                j
                for j, pick in enumerate(deck.picks)
                if pick.pair.identity not in seen and len(state.alternatives(pick.pair.votes)) > 1
            ]
            if not candidates:
                break
            index = candidates[int(rng.integers(len(candidates)))]
            pick = deck.picks[index]
        else:
            pick = deck.select(state, seen)
            if pick is None:
                break
            index = deck.picks.index(pick)
        seen.add(pick.pair.identity)
        y = int(reference[index, target])
        answer = respond(y) if turn < lies else y
        mistakes += reference[index, :64] != answer
        state = state.update(pick.pair.votes[answer])
        ensure(
            state.exact == codes_within(mistakes, 0) and state.possible == codes_within(mistakes, 1),
            "different surviving programs",
        )
        asked.append(index)
    return asked, state


def replay(deck, reference, target, task, asked):
    lies = 0 if task == "unrepresented" else int(task[-1])
    topic = Topic()
    for t, index in enumerate(asked):
        label = int(reference[index, target])
        topic = topic.taught(deck.picks[index].pair, respond(label) if t < lies else label)
    return topic


def answers(data, state):
    if not state.n:
        return np.full(len(data), 3, dtype=np.uint8)
    result = data[:, state.rules()]
    return np.where((result == result[:, 0:1]).all(axis=1), result[:, 0], 3).astype(np.uint8)


def counts(truth, pred):
    return [int((truth == pred).sum()), int(((pred < 3) & (truth != pred)).sum()), int((pred == 3).sum())]


def transfer(book, words, pairs, predicted):
    for pair, want in zip(pairs, predicted, strict=True):
        reply = book.compare(words, pair)
        got = ANSWERS.index(reply["winner"]) if reply["winner"] else 3
        ensure(got == want and not reply["physical_authority"], "wrong comparison answer")


def combine(labels, first, second):
    if not first.n or not second.n:
        return np.full(len(labels), 3, dtype=np.uint8)
    a = labels[:, first.rules()]
    b = labels[:, second.rules()]
    result = np.full(len(labels), 3, dtype=np.uint8)
    for k in range(3):
        approved = (a == k).all(axis=1) if k else np.zeros(len(labels), bool)
        with_ties = ((a == k) | (a == 0)).all(axis=1) & (b == k).all(axis=1)
        result[approved | with_ties] = k
    return result


def make_body(rec):
    return [[int(x) for x in card(sample)] for sample in rec]


def labels(raw):
    ensure(set(raw["devices"]) == set(PLANTS), "unexpected apparatus")
    out = {}
    for k in PLANTS:
        row = raw["devices"][k]
        ensure(
            len(bytes.fromhex(row["output"])) == 32
            and row["starts"] == [i * (trust_eval.SHAPES[k][1] - 25) // 39 for i in range(40)],
            "incorrect device sampling",
        )
        out[k] = decode(row["labels"], 20)
    return out, decode(raw["reverse"], 200)


def evaluate(raw, actual=None):
    ensure(len(raw["train"]) == len(raw["legs"]) == 8, "participant count")
    devices, rev = labels(raw)
    ensure(not np.any(rev[:, 6]), "reversal must keep range")
    valid = actual is not None
    summary = {}
    log = []
    for p in range(1, 9):
        deck = Deck(make_body(raw["train"][p - 1]))
        ensure(len(deck.picks) == 171, "repeated item")
        teacher = votes([q.pair for q in deck.picks])
        leg = tests(p, raw["legs"])
        checks = {"leg": votes(leg), **devices}
        earlier = {}
        person = {}
        for task in TASKS:
            totals = Counter()
            forward = {}
            theories = {}
            transcripts = []
            display = {key: np.zeros(3, dtype=int) for key in SOURCES}
            keys = range(64, 68) if task == "unrepresented" else range(64)
            for code in keys:
                bound = earlier[task[-1], code] if task.startswith("matched") else MAX_ASK
                asked, state = learn(deck, teacher, p, code, task, bound)
                if task.startswith("active"):
                    earlier[task[-1], code] = len(asked)
                transcripts.append([asked, f"{state.exact:016x}", f"{state.possible:016x}"])
                theories[code] = state
                totals["trials"] += 1
                totals["questions"] += len(asked)
                totals["infeasible"] += int(state.n == 0)
                totals["identified"] += int(state.n == 1 and state.possible == 1 << code)
                totals["incorrect_unique"] += int(state.n == 1 and state.possible != 1 << code)
                totals["uncertain"] += int(state.n > 1)
                if task != "unrepresented" and task[-1] != "2":
                    ensure(
                        state.possible & (1 << code), "eliminated true rule despite matching assumptions"
                    )
                if valid:
                    topic = replay(deck, teacher, code, task, asked)
                    ensure(topic.model == state, "manual vs client update")
                    # Compare through the same restored object used by the web lab.
                    book = Comparisons.read(Comparisons({"詞": topic}).pack())
                    ensure(book.items["詞"].model == state, "restore changed programs")
                    if code in [6, 8]:
                        forward[code] = book.topic("詞")
                for key, test in checks.items():
                    pred = answers(test, state)
                    if valid:
                        transfer(book, ["詞"], leg if key == "leg" else actual[key], pred)
                    display[key] += counts(test[:, code], pred)
            if 6 in theories:
                combined = combine(rev, theories[6], theories[8])
                if valid:
                    compound = Comparisons({"起": forward[6], "迄": forward[8]})
                    transfer(compound, ["起", "迄"], actual["reverse"], combined)
                display["reverse"] = np.array(counts(rev[:, 8], combined))
            device = sum(display[k] for k in PLANTS)
            display["devices"] = device
            for k, y in display.items():
                for label, a in zip(("right", "wrong", "silent"), y, strict=True):
                    totals[k + "_" + label] = int(a)
            summary.setdefault(task, Counter()).update(totals)
            person[task] = dict(transcripts=transcripts, summary=dict(totals))
        log.append(person)
        if valid:
            print("complete", p, flush=True)
    return log, {key: dict(amount) for key, amount in summary.items()}


def audit(doc):
    ensure(
        doc["schema"] == "tfcd.comparison.v1"
        and doc["protocol"] == digest(PROTOCOL)
        and doc["dsads"] == SHA
        and doc["devices"] == FILESET
        and not doc["physical_authority"],
        "wrong comparison settings",
    )
    log, totals = evaluate(doc["inputs"])
    ensure(log == doc["log"] and totals == doc["totals"], "word learning decisions changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    dsads = args.data / "dsads-uci.zip"
    ensure(digest(dsads) == SHA, "different DSADS data")
    contents = dict(inputs(dsads, args.data))
    raw = contents.pop("data")
    log, totals = evaluate(raw, contents)
    for key, x in totals.items():
        print(
            key,
            *[
                x[k]
                for k in (
                    "questions",
                    "identified",
                    "incorrect_unique",
                    "uncertain",
                    "infeasible",
                    "devices_right",
                    "devices_wrong",
                    "devices_silent",
                    "leg_right",
                    "leg_wrong",
                )
            ],
            flush=True,
        )
    doc = dict(
        schema="tfcd.comparison.v1",
        protocol=digest(PROTOCOL),
        dsads=SHA,
        devices=FILESET,
        physical_authority=False,
        inputs=raw,
        log=log,
        totals=totals,
    )
    audit(doc)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
