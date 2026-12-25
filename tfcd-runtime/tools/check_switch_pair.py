"""Recompute HAR switch trios from empty sessions without restoring any cut checkpoint."""

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from capacity_build import compile_variant
from check_choice_transfer import alternate, frozen, raw_actions, ref_scores
from check_disjoint import draw, parse
from check_late_audit import step
from check_validity import ROOT, require, sha
from check_vote_strength import replay, scalar_margin

from tfcd.artifacts import fixture
from tfcd.session import AuditSession

RULES = "0d7c88215d33a097a572b594d0adc497db27d8f1116256c425216f9ee1488b3b"
SEALED = "35e8d6b9bd982ce4a4bc2a2ed416d6ed4c5bc4aefcf761d0b4ce5ab809f3e285"
CHECKS = (1, 2, 3, 5, 10, 20)


def tally(rows):
    buckets = {k: Counter() for k in ("all", "changed", "same")}
    for y, _, _, s, a, h, p, c, m, cr, mr in rows:
        marks = dict(
            n=1,
            A=a == y,
            H=h == y,
            P=p == y,
            C=c == y,
            M=m == y,
            C3=cr == y,
            M3=mr == y,
            switch_H=(h if s else cr) == y,
            switch_C=(c if s else cr) == y,
            replace_H=(h if s else a) == y,
            replace_C=(c if s else a) == y,
            PA_both=p == a == y,
            CH_both=c == h == y,
        )
        buckets["all"].update(marks)
        buckets["changed" if s else "same"].update(marks)
    return {k: {name: int(count[name]) for name in buckets["all"]} for k, count in buckets.items()}


def compare(triples):
    events = {str(t): [0] * 8 for t in CHECKS}
    gaps = {2: [0] * 21, 4: [0] * 21}
    for tr in triples:
        first = [next((j for j, row in enumerate(trail, 1) if row[3]), 21) for trail in tr]
        for t in CHECKS:
            bits = "".join("1" if seen <= t else "0" for seen in first)
            events[str(t)][int(bits, 2)] += 1
        for k, hist in gaps.items():
            index = next((j for j in range(1, 21) if tr[1][j - 1][k] != tr[2][j - 1][k]), 0)
            require(index != 1, "first observation")
            hist[index] += 1
    worlds = {}
    initial = {}
    covers = []
    advances = []
    for i, name in enumerate(("stay", "fault", "flip")):
        initial[name] = tally([tr[i][0] for tr in triples])
        worlds[name] = tally([item for tr in triples for item in tr[i]])
        t = worlds[name]["all"]
        require(t["n"] == 20 * len(triples), "missing steps")
        covers.append(min(t["switch_H"] - t[key] for key in ("M3", "C3", "H")))
        advances.append(t["switch_H"] - t["C3"])
    return dict(
        n=len(triples),
        joint=events,
        divergent_context=gaps[2],
        divergent_action=gaps[4],
        first=initial,
        worlds=worlds,
        detects=events["20"][1] > len(triples) // 2,
        selects=min(covers) >= 0 and max(advances) > 0,
    )


def seal(model, lib, x, y, people, points, c, m, table):
    refs = [r[0] for r in ref_scores(x, y, x[:0])]
    mark, entries = replay(model, lib, x, y, refs, scalar_margin(x, y), None)
    actions = raw_actions(entries, c, m, table)
    h = hashlib.sha256(bytes.fromhex(mark))
    h.update(bytes(people.tolist()))
    for point in points:
        h.update(int(point).to_bytes(2, "little"))
    h.update(actions.tobytes())
    return h.digest(), actions


def observe(agent, x, t, reported, prev):
    choice = step(agent, x, reported[t - 1] if t else None, t)
    a = choice.action
    h = int.from_bytes(choice.raw[80:88], "little")
    ctx = choice.context
    require(choice.local == (t < 2), "safety path")
    if t <= 1:
        require(a == h and prev == ctx, "forced")
        p = a
    elif prev == ctx:
        p = agent.recall(x[t], ctx)
        require(p == a, "unchanged cue")
    else:
        frozen = agent.checkpoint()
        require(a == agent.recall(x[t], ctx), "issued cue")
        p = agent.recall(x[t], prev)
        require(agent.checkpoint() == frozen, "read changed checkpoint")
    return choice.raw, (ctx, int(ctx != prev), a, h, p)


def with_votes(t, truth, received, fields, c, m, local):
    h = fields[3]

    def decide(source):
        if t < 2:
            return h
        positions = range(max(2, t - 3), t)
        wins = sum(source[j] == received[j] for j in positions)
        base = sum(local[j] == received[j] for j in positions)
        return source[t] if wins > base else h

    return (
        int(truth[t]),
        int(received[t]),
        *fields,
        c[t] if t >= 2 else h,
        m[t] if t >= 2 else h,
        decide(c),
        decide(m),
    )


def primary(lib, model, x, y, c, m, points, ref):
    agent = AuditSession(model, library=lib, guarded=True)
    prev = 0
    rows = []
    local = []
    anchors = {}
    for t in range(680):
        raw, fields = observe(agent, x, t, y, prev)
        row = with_votes(t, y, y, fields, c, m, local)
        require(
            [row[j] for j in (4, 5, 7, 8, 9, 10)] == ref[t, [0, 1, 8, 9, 10, 11]].tolist(),
            "previous answers",
        )
        rows.append(row)
        local.append(row[5])
        prev = row[2]
        if t in points or t - 1 in points:
            anchors[t] = (raw, agent.checkpoint())
    return rows, anchors


def intervention(lib, model, x, y, c, m, cut, corrupt, rows, anchors):
    truth = y.copy()
    truth[cut : cut + 21] ^= 1
    received = truth.copy()
    if corrupt:
        received[cut] = y[cut]
    agent = AuditSession(model, library=lib, guarded=True)
    local = []
    for t in range(cut + 1):
        out = step(agent, x, received[t - 1] if t else None, t)
        h = int.from_bytes(out.raw[80:88], "little")
        require((out.context, out.action, h) == (rows[t][2], rows[t][4], rows[t][5]), "prefix drift")
        local.append(h)
    require((out.raw, agent.checkpoint()) == anchors[cut], "inconsistent prefix state")
    prev = out.context
    branch = []
    for t in range(cut + 1, cut + 21):
        raw, fields = observe(agent, x, t, received, prev)
        item = with_votes(t, truth, received, fields, c, m, local)
        if corrupt and t == cut + 1:
            require((raw, agent.checkpoint()) == anchors[t], "first state differs")
            require(item[2:] == rows[t][2:] and item[0] != rows[t][0], "first action")
        local.append(item[5])
        prev = item[2]
        branch.append(item)
    return branch


def sign(h, items):
    for row in items:
        require(len(row) == 11, "row size")
        h.update(bytes(row))


def collect(lib, models, sensors, side, parent):
    donor = sensors[side]
    center, scale = donor[0].mean(0), donor[0].std(0)
    logs = []
    full = {"fixed": [], "reversing": []}
    trials = {"enter": [], "return": []}
    for rep in range(3):
        for i, model in enumerate(models):
            x, y, owners = draw(donor, side, rep, i, center, scale)
            q, z, people = draw(sensors[1 - side], 1 - side, rep, i, center, scale)
            require(set(people).isdisjoint(owners), "duplicate person")
            c = frozen(lib, model, x, y, q)
            m = bytes(map(int, ref_scores(x, y, q)[1][1]))
            cuts = np.random.default_rng([25122617, side, rep, i]).integers(33, size=4) + np.array(
                [144, 284, 404, 544]
            )
            h = hashlib.sha256()
            for name in ("fixed", "reversing"):
                targets = z if name == "fixed" else alternate(z, cuts)
                signature, ref = seal(model, lib, q, targets, people, cuts, c, m, parent["table"])
                require(signature.hex() == parent["worlds"][name]["traces"][len(logs)], "baseline trace")
                h.update(signature)
                rows, anchors = primary(lib, model, q, targets, c, m, cuts, ref)
                full[name].extend(rows[60:])
                sign(h, rows)
                if name == "fixed":
                    continue
                for k, p in enumerate(cuts.tolist()):
                    trio = [
                        intervention(lib, model, q, targets, c, m, p, error, rows, anchors)
                        for error in (False, True)
                    ]
                    trio.append(rows[p + 1 : p + 21])
                    for history in trio:
                        sign(h, history)
                    trials[("enter", "return")[k % 2]].append(trio)
            logs.append(h.hexdigest())
    require(
        all(len(v) == 37200 for v in full.values()) and all(len(v) == 120 for v in trials.values()),
        "sample",
    )
    return dict(
        traces=logs,
        long={k: tally(v) for k, v in full.items()},
        windows={k: compare(v) for k, v in trials.items()},
    )


def verify(har, report):
    folder = ROOT / "research"
    source = folder / "evidence/choice-transfer.json"
    require(sha(source) == SEALED and sha(folder / "SWITCH_PAIR_PROTOCOL.md") == RULES, "lineage")
    old = json.loads(source.read_bytes())
    require(sha(har) == old["har"], "archive")
    sensor = list(parse(har))
    models = fixture()[0]
    saved = json.loads(report.read_bytes())
    actual = {}
    code = json.loads((folder / "evidence/capacity.json").read_bytes())["source"]
    with tempfile.TemporaryDirectory() as temp:
        for arm in ("native", "dual64"):
            lib = compile_variant(Path(temp), arm)
            require(
                {n: sha(Path(temp) / arm / "src" / (n + ".rs")) for n in ("actor", "control")}
                == code[arm],
                "layout",
            )
            for side in (0, 1):
                key = f"{arm}/{side}"
                result = collect(lib, models, sensor, side, old["directions"][key])
                for field in ("traces", "long", "windows"):
                    require(result[field] == saved["directions"][key][field], key + " " + field)
                actual[key] = result
                print("Verified", key, flush=True)
    expected = dict(
        schema="tfcd.switch-pair.v1",
        har=sha(har),
        parent=SEALED,
        protocol=RULES,
        windows=4 * 60 * 4,
        paired_steps=4 * 60 * 4 * 20 * 3,
        stream_steps=4 * 60 * 2 * 680,
        directions=actual,
    )
    require(saved == expected, "final summary")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    verify(args.har, args.report)
