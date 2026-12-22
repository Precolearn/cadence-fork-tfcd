"""Stress challenge questions against stored, hidden native responses."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import recall_eval
import second_eval

from tfcd.artifacts import digest, fixture
from tfcd.inquiry import inquire, narrow
from tfcd.journal import Record
from tfcd.second_look import SecondLook
from tfcd.trace import ensure

PROTOCOL = Path(__file__).resolve().parents[1] / "research/VERIFY_RECALL_PROTOCOL.md"
SCHEDULE = ("clean", "missing", "first", "second", "third", "two", "stale")
STRATEGIES = {
    "consensus": (0, 0, False),
    "ordered": (1, 0, True),
    "active": (1, 0, False),
    "robust": (3, 1, False),
}
PARENT = bytes.fromhex(Record(0, 0, 0, bytes(32), b"").digest)


def archive(path, output, prior):
    output.mkdir(mode=0o700)
    cues = second_eval.load(path)
    m, x, y = fixture()
    for i, item in enumerate(prior["records"]):
        p, k = divmod(i, 19)
        seed = recall_eval.session_index(p, k)
        data = (
            [cues[0, p, j] for j in (k, k, (k + 2) % 19)],
            [cues[1, p, j] for j in (k, (k + 1) % 19, (k + 2) % 19)],
        )
        memory, result = second_eval.train(data, m[seed], x[seed], y[seed])
        tx = Record(1, 0, 420, PARENT, memory.checkpoint())
        expected = item["results"]["extra"]
        ensure(
            tx.digest == expected["hash"] and all(result[v] == expected[v] for v in result),
            "changed memory",
        )
        with (output / f"{i:03d}.bin").open("xb") as f:
            f.write(tx.encode())
        if k == 18:
            print("verified", p + 1, flush=True)


def pool(x, role, j):
    examples = x[420 + j * 4 : 424 + j * 4]
    targets = x[560 + j * 4 : 564 + j * 4]
    values = np.concatenate((examples, targets))
    return values[:, [2, 3, 0, 1]] if role == 2 else values


def labels(y, role, j):
    tests = 1 - y[420 + j * 4 : 424 + j * 4]
    trials = y[560 + j * 4 : 564 + j * 4]
    values = np.concatenate((tests, trials))
    return tuple(int(v) for v in (values if role != 1 else 1 - values))


def encode(votes):
    return bytes(sum(v << i for i, v in enumerate(row)) for row in votes).hex()


def decode(code):
    return tuple(tuple((n >> i) & 1 for i in range(8)) for n in bytes.fromhex(code))


def restore(root, i, seed, prior, models):
    item = Record.decode((root / f"{i:03d}.bin").read_bytes())
    ensure(item.digest == prior["records"][i]["results"]["extra"]["hash"], "changed observation journal")
    return SecondLook(models[seed], item.data), item.digest


def policies(root, prior):
    m, x, y = fixture()
    output = []
    for i in range(152):
        seed = i % 20
        memory, tag = restore(root, i, seed, prior, m)
        before = memory.checkpoint()
        answers = []
        for role in range(3):
            for j in range(30):
                group = pool(x[seed], role, j)
                full = memory.responses(group)
                answers.append(encode(full))
                if j == 0:
                    truth = labels(y[seed], role, j)

                    def teacher(v, group=group, truth=truth):
                        where = np.flatnonzero(np.all(group[:4] == v, axis=1))
                        ensure(len(where) == 1, "disclosed target")
                        return truth[int(where[0])]

                    interactive = inquire(memory, group[:4], group[4:], teacher)
                    ensure(interactive == narrow(full, truth.__getitem__), "changed interactive sampler")
        ensure(memory.checkpoint() == before, "destructive query")
        output.append(dict(hash=tag, votes=answers))
    return output


@lru_cache(maxsize=16384)
def trace(code, truth, name, schedule):
    budget, errors, ordered = STRATEGIES[name]
    altered = {"first": (1,), "second": (2,), "third": (3,), "two": (1, 2)}.get(schedule, ())
    votes = decode(code)
    calls = []

    def ask(i):
        ensure(i in range(4) and i not in calls, "unavailable question")
        calls.append(i)
        return None if schedule == "missing" else truth[i] ^ int(len(calls) in altered)

    reply = narrow(votes, ask, budget=budget, errors=errors, ordered=ordered)
    ensure(len(calls) <= budget and len(calls) == len(reply.history), "question count")
    received = sum(v is not None for _, v in reply.history)
    mistakes = sum(v is not None and truth[i] != v for i, v in reply.history)
    true_targets = tuple(k ^ int(schedule == "stale") for k in truth[4:])
    covered = truth[:4] + true_targets in votes
    yes = sum(c == v for c, v in zip(reply.decisions, true_targets, strict=True))
    no = reply.decisions.count(None)
    wrong = 4 - yes - no
    if covered and mistakes <= errors:
        ensure(not wrong, "unanimity failed with a realizable rule")
    audit = bytes(
        [3 if i is None else i for i in reply.decisions]
        + [4 * len(calls) + received]
        + [i * 3 + (2 if v is None else v) for i, v in reply.history]
    )
    return yes, wrong, no, len(calls), received, covered, mistakes, audit


def totals(rows, prior):
    _, x, y = fixture()
    ensure(len(rows) == 152 and len(prior["records"]) == 152, "changed population")
    cases = []
    for s in range(20):
        v = x[s, 420:]
        ensure(len(v) == len(np.unique(v, axis=0)), "reused readings")
    for i, row in enumerate(rows):
        ensure(
            row["hash"] == prior["records"][i]["results"]["extra"]["hash"] and len(row["votes"]) == 90,
            "different source",
        )
        for n, code in enumerate(row["votes"]):
            r, j = divmod(n, 30)
            table = decode(code)
            ensure(
                1 <= len(table) <= 8 and table == tuple(sorted(set(table))) and encode(table) == code,
                "invalid reactions",
            )
            cases.append((code, labels(y[i % 20], r, j), r))

    answer = {}
    for condition in SCHEDULE:
        answer[condition] = {}
        for strategy in STRATEGIES:
            scores = [[0, 0, 0] for _ in range(3)]
            asked = received = covered = bad = bad_covered = altered = 0
            h = hashlib.sha256()
            for code, truth, r in cases:
                good, wrong, abstain, q, a, valid, off, raw = trace(code, truth, strategy, condition)
                scores[r][0] += good
                scores[r][1] += wrong
                scores[r][2] += abstain
                bad += wrong
                bad_covered += valid * wrong
                asked += q
                received += a
                covered += valid
                altered += off
                h.update(raw)
            answer[condition][strategy] = dict(
                scores=scores,
                asked=asked,
                received=received,
                covered=covered,
                errors=[bad_covered, bad - bad_covered],
                flips=altered,
                trace=h.hexdigest(),
            )
    return answer


def audit(doc, prior, root=None):
    ensure(
        doc["schema"] == "tfcd.inquiry.v1"
        and doc["protocol"] == digest(PROTOCOL)
        and doc["totals"] == totals(doc["rows"], prior),
        "changed active recall",
    )
    if root is not None:
        ensure(policies(root, prior) == doc["rows"], "changed native alternatives")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path, help="DSADS unmodified zip")
    p.add_argument("--prior", type=Path, default=PROTOCOL.parent / "evidence/second-look.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--replay", action="store_true", help="reopen an existing verified archive")
    args = p.parse_args()
    prior = json.loads(args.prior.read_bytes())
    ensure(
        prior["protocol"] == digest(second_eval.PROTOCOL) and not prior["pilot"], "incomplete paired run"
    )
    if not args.replay:
        archive(args.source, args.archive, prior)
    rows = policies(args.archive, prior)
    doc = dict(schema="tfcd.inquiry.v1", protocol=digest(PROTOCOL), rows=rows, totals=totals(rows, prior))
    audit(doc, prior)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
    for k, groups in doc["totals"].items():
        r = groups["robust"]
        print(k, np.sum(r["scores"], axis=0), r["covered"], r["errors"], r["received"])


if __name__ == "__main__":
    main()
