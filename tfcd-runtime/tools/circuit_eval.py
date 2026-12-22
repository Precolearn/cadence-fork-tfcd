"""Before/after a paid diagnostic, with undetectable rewiring and two negative transfer controls."""

import argparse
import json
import lzma
from copy import deepcopy
from itertools import product
from pathlib import Path
from random import Random

import circuit_reference as ref
import joint_eval
import joint_reference
import numpy as np

from tfcd.artifacts import digest, write
from tfcd.circuit_lesson import Fieldbook, Page
from tfcd.circuit_room import comparisons
from tfcd.circuits import DOMAIN, MECHANISMS, Reasoner, diagnose, goal_plan, perform
from tfcd.experience import PUBLIC, tape
from tfcd.intervals import INVALID
from tfcd.joint import Joint
from tfcd.joint_rules import POSSIBLE
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "tfcd.circuit-study.v1"
LIMIT = 768
EXTENSION = 96
PASSES = 16
GOALS = tuple(product(range(3), (0, 1)))


def seal():
    return {
        key: digest(ROOT / key)
        for key in (
            "research/CIRCUIT_PROTOCOL.md",
            "tools/circuit_eval.py",
            "tools/circuit_reference.py",
            "src/tfcd/circuits.py",
            "src/tfcd/circuit_lesson.py",
            "src/tfcd/circuit_room.py",
            "src/tfcd/joint.py",
            "src/tfcd/joint_rules.py",
            "src/tfcd/joint_stream.py",
            "src/tfcd/selective.py",
            "src/tfcd/experience.py",
            "src/tfcd/intervals.py",
            "tools/joint_eval.py",
            "tools/joint_reference.py",
        )
    }


def goal_rows(arm, actual=None):
    results = []
    for i, bit in GOALS:
        status, plan = goal_plan(arm.domain, arm.options(), i, bit)
        if actual is None:
            results.append(
                [status] if plan is None else [status, plan.base, plan.site, list(plan.outcomes)]
            )
        elif plan:
            test = perform(actual, plan)
            results.append([i, bit, test.after, (test.after is not None and test.after >> i & 1 == bit)])
    return results


def probe(arm, actual, t):
    plan = diagnose(arm.domain, arm.options())
    test = perform(actual, plan)
    effect = arm.accept(test, t)
    return [list(test), effect, list(arm.options())]


def trial(r, seed, reverse):
    env = DOMAIN[r]
    generator = Random(391049 + 997 * seed + 31 * env)
    agent = Joint()
    arm = Reasoner()
    buf = bytearray()

    def see(count, g):
        seq = bytes(generator.choice(POSSIBLE[env]) for _ in range(count))
        if not g.schedule.rounds:
            seq = bytes([seq[0] + 16]) + seq[1:]
        return seq, joint_eval.encode_run(g, seq, reverse, None, None)

    for _ in range(LIMIT):
        _, raw = see(1, agent)
        buf.extend(raw)
        arm.refresh(agent.rules)
        if arm.domain:
            break
    if not arm.domain:
        return None, None, bytes(buf)
    step = agent.schedule.rounds
    opts = arm.options()
    result = dict(options=list(opts), initial=goal_rows(arm), trial=None)
    if len(opts) > 1:
        result["trial"] = probe(arm, r, step)[0]
    result["later"] = goal_rows(arm)
    result["resolved"] = list(arm.options())
    result["inverse"] = probe(deepcopy(arm), r ^ 15, step)
    result["rerouted"] = {}
    path = [
        step,
        sum(agent.schedule.seen(i) for i in range(3)),
        agent.schedule.joint,
        joint_eval.fingerprint(buf),
        None,
    ]
    if len(opts) > 1:
        state = agent.pack()
        tail, reference = see(EXTENSION, agent)
        path[-1] = joint_eval.fingerprint(reference)
        buf.extend(reference)
        for new in opts:
            if new == r:
                continue
            ensure(DOMAIN[new] == env, "different support")
            same = Joint.read(state)
            test = deepcopy(arm)
            suffix = bytearray()
            for x in tail:
                suffix.extend(joint_eval.encode_run(same, bytes([x]), reverse, None, None))
                test.refresh(same.rules)
            ensure(reference == suffix and same == agent and arm == test, "observed invisible switch")
            result["rerouted"][str(new)] = dict(
                before=list(test.options()),
                presses=goal_rows(test, new),
                recheck=probe(test, new, step + EXTENSION),
            )
    return result, path, bytes(buf)


def capture(out, reverse):
    rows = {}
    traces = {}
    failed = []
    for r in reversed(MECHANISMS) if reverse else MECHANISMS:
        row = None
        for i in range(PASSES):
            actual, path, log = trial(r, i, reverse)
            if actual is None:
                failed.append([r, i])
                continue
            if row is None:
                row = actual
                rows[str(r)] = dict(**actual, paths=[])
            else:
                ensure(row == actual, "outcome depends on seed")
            rows[str(r)]["paths"].append(path)
            traces[r, i] = log
    ensure(not failed, f"unresolved pathways {failed!r}")
    with lzma.open(out / "trials.xz", "xb", preset=1) as handle:
        for key in sorted(traces):
            handle.write(traces[key])
    return rows


def name_example():
    b = Fieldbook()
    ensure(b.advance("lights", 256, True) == 131, "different lamp bootstrap")
    b.remember("lights", 2, "異色")
    ensure(b.words["異色"].table.code == 6, "unexpected named function")
    return b


def distribution(seq, rows):
    labels = np.frombuffer(seq, dtype=np.uint8) & 7
    a = np.frombuffer(rows, dtype=joint_eval.TYPES)
    ensure(np.array_equal(a["truth"], labels), "unknown public signal")

    def hist(data):
        return np.bincount(data, minlength=8).tolist()

    return ref.grade(hist(labels[a["requested"] == 7])), ref.grade(hist(labels))


def public(out, reverse):
    book = name_example()
    groups = {}
    for k in reversed(PUBLIC) if reverse else PUBLIC:
        seq, _ = joint_eval.prepare(tape(k), INVALID)
        f = out / (k + ".xz")
        p = Page(k)
        log = joint_eval.encode_run(p.joint, seq, reverse, None, None)
        f.write_bytes(lzma.compress(log, preset=1))
        selected, all_rows = distribution(seq, log)
        # These are counts over acquired triples only. All-position scoring stays separate.
        p.observations = selected["counts"][:]
        info = comparisons(book, p)[0]
        ensure(
            all(
                selected[j] == info[j] for j in ("tested", "matching", "conflicts", "example", "covered")
            ),
            "comparison changed from the lab",
        )
        groups[k] = dict(
            selected=selected,
            all=all_rows,
            archive=digest(f),
            trace=joint_eval.fingerprint(log),
            source=joint_eval.fingerprint(tape(k)),
        )
        print(k, selected, all_rows, flush=True)
    return groups


def replay(doc, folder):
    with lzma.open(folder / "trials.xz") as data:
        for r in ref.RULES:
            for i, (step, cost, joint, head, tail) in enumerate(doc["rows"][str(r)]["paths"]):
                first = data.read(step * joint_eval.ROW.size)
                ensure(joint_eval.fingerprint(first) == head, "changed critical moment")
                other = b""
                if tail:
                    other = data.read(EXTENSION * joint_eval.ROW.size)
                    ensure(joint_eval.fingerprint(other) == tail, "changed residual")
                log = joint_eval.ROW.iter_unpack(first + other)
                source = ref.samples(r, i, step + (EXTENSION if tail else 0))
                ledger = joint_reference.Ledger("adaptive")
                chosen = together = 0
                for k, (value, row) in enumerate(zip(source, log, strict=True)):
                    ensure(value == row[0], "wrong hidden value")
                    ledger.accept(row, k == 0)
                    if k < step:
                        chosen += row[1].bit_count()
                        together += int(row[1] == 7)
                    ensure(
                        (k + 1 >= step) == any(code < 16 for code in ledger.formulas),
                        "wrong first qualification",
                    )
                ensure((chosen, together) == (cost, joint), "wrong acquisition costs")
        ensure(not data.read(1), "trailing records")


def audit(doc, folder=None, baseline=None, *, independent=False):
    ensure(
        doc["schema"] == SCHEMA
        and doc["sources"] == seal()
        and doc["summary"] == ref.summarize(doc["rows"]),
        "inconsistent experiment",
    )
    ensure(
        set(doc["transfer"]) == set(PUBLIC) and doc["origin"] == name_example().words["異色"].pack(),
        "different named rule",
    )
    for k in PUBLIC:
        data = doc["transfer"][k]
        n = 8278 if k == "movement" else 2049280
        seen = data["selected"]
        full = data["all"]
        ensure(
            data["source"] == joint_eval.fingerprint(tape(k))
            and seen == ref.grade(seen["counts"])
            and full == ref.grade(full["counts"])
            and full["tested"] == n
            and seen["tested"] in (n // 12, n // 12 + 1)
            and all(a <= b for a, b in zip(seen["counts"], full["counts"], strict=True)),
            "different public count",
        )
        if folder:
            path = folder / (k + ".xz")
            ensure(data["archive"] == digest(path), "wrong public archive")
            seq, _ = joint_eval.prepare(tape(k), INVALID)
            raw = lzma.decompress(path.read_bytes())
            ensure(
                data["trace"] == joint_eval.fingerprint(raw) and distribution(seq, raw) == (seen, full),
                "changed public scores",
            )
            if baseline is not None:
                key = "motion" if k == "movement" else k
                with lzma.open(baseline / (key + "-adaptive.xz")) as recorded:
                    ensure(recorded.read(len(raw)) == raw, "differs from the audited observation run")
            elif independent:
                verifier = joint_reference.Ledger("adaptive")
                for j, row in zip(seq, joint_eval.ROW.iter_unpack(raw), strict=True):
                    verifier.accept(row, j >= 16)
    if folder:
        ensure(
            json.loads((folder / "report.json").read_bytes()) == doc
            and digest(folder / "trials.xz") == doc["archive"],
            "changed archive",
        )
        if independent:
            replay(doc, folder)


def study(out, reverse):
    out.mkdir(mode=0o700)
    rows = capture(out, reverse)
    stats = ref.summarize(rows)
    print(stats, flush=True)
    result = dict(
        schema=SCHEMA,
        sources=seal(),
        rows=rows,
        summary=stats,
        archive=digest(out / "trials.xz"),
        origin=name_example().words["異色"].pack(),
        transfer=public(out, reverse),
    )
    audit(result)
    write(out / "report.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--joint", type=Path)
    op = parser.add_mutually_exclusive_group()
    op.add_argument("--reverse", action="store_true")
    op.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        audit(json.loads((args.out / "report.json").read_bytes()), args.out, args.joint, independent=True)
        print("verified recorded observations and intervention outcomes")
    else:
        study(args.out, args.reverse)
