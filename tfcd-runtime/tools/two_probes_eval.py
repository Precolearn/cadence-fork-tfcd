"""Compare one receiver example against two opposite donor examples at identical fees."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_personal import examples, unpack
from check_quorum import bits
from check_validity import ROOT, require, sha
from disjoint_eval import banks, selection
from personal_eval import ballot
from quorum_eval import pack
from requery_eval import CASES, monitor, simulation

PLAN = "4a54eef809e140df2c0f174620f3bc46422999d59fd811df595040e2bc488adc"
PARENT = "3835407bbabc538308eb9268fb5e3bfb2bc082ab4556236386f4d4761703dcd8"
PROTOCOL = ROOT / "research/TWO_PROBES_PROTOCOL.md"
SOURCE = ROOT / "research/evidence/requery.json"
TRIALS = (*CASES, "sender", "receiver", "bad_probe")
STRATEGIES = (
    "C",
    "M",
    "L",
    "G",
    "Lr",
    "P",
    "B2",
    "M2",
    "B1",
    "M1",
    "any2",
    "D1",
    "D2",
    "D1_M",
    "D2_M",
    "oracle",
)
SEED = 25122609


def input_lock(har, donor, ledger):
    require(sha(PROTOCOL) == PLAN and sha(SOURCE) == PARENT, "design")
    parent = json.loads(SOURCE.read_bytes())
    require(
        sha(har) == parent["inputs"]["har"]
        and sha(donor) == parent["inputs"]["donor"]
        and sha(ledger) == parent["trace"],
        "source identity",
    )


def select(row):
    asked = bits(row, "queries")[:64]
    label = bits(row, "actions")[:64] ^ (1 - bits(row, "judgments")[:64])
    ids = []
    for bit in (0, 1):
        seen = np.flatnonzero((asked == 1) & (label == bit))
        require(len(seen) > 0, "missing donor answer")
        ids.append(int(seen[0]))
    return ids


def donors(har, path):
    pool = banks(har)
    result = {}
    for line in path.open(encoding="ascii"):
        row = json.loads(line)
        if row["variant"] != "dual64":
            continue
        side, rep, i, past = [row[k] for k in ("side", "rep", "i", "world")]
        ticks = select(row)
        x, y, owners = pool[side]
        idx = selection(y, rep, i, side)[ticks]
        require(len(x) == len(y) and np.all(owners[idx] % 2 == side), "donor")
        result[1 - side, rep, i, past] = dict(ticks=ticks, rows=idx.tolist(), answers=y[idx].tolist())
    require(len(result) == 240, "anchor coverage")
    return result


def desired(n, first, case):
    changed = np.zeros((2, n), dtype=bool)
    if case not in ("fixed", "bad_first", "bad_probe", "sender"):
        end = 3 * n // 4 if case == "return" else n
        affected = [first] if case == "same" else [1 - first] if case == "other" else [0, 1]
        changed[affected, n // 2 : end] = True
    return changed


def probe_answers(q, anchors, noise, truth, case):
    n = len(q)
    indices = np.arange(7, n, 4)
    source = truth.copy()
    if case == "sender":
        source[:, n // 2 :] = True
    if case in ("receiver", "masked", "stale"):
        source[:] = False
    labels = np.asarray(anchors)[np.arange(len(indices)) % 2]
    target = np.zeros(n, dtype=int)
    target[indices] = labels ^ source[labels, indices]
    _, responses, cost = ballot(target, noise)
    out = q.copy()
    out[indices] = responses[indices]
    if case == "bad_probe":
        out[7] ^= 1
    return out, cost


def states(reply):
    """Remember the latest observation and last confirmed pair separately for each old answer."""
    answer = np.zeros((2, 2), dtype=bool)
    history = np.zeros((2, 2, len(reply)), dtype=bool)
    previous = [None, None]
    for t in range(len(reply)):
        j = t - 5
        if j >= 7 and j % 4 == 3:
            s = (j - 7) // 4 % 2
            value = reply[j] != s
            answer[0, s] = value
            if previous[s] == value:
                answer[1, s] = value
            previous[s] = value
        history[:, :, t] = answer
    return history


def routes(base, history, target):
    c, m, _, _, local, _ = base
    i = np.arange(len(c))
    a1, a2 = history[:, c, i]
    b1, b2 = history[:, m, i]
    oracle = np.where(c == target, c, local)
    return np.stack(
        (
            *base,
            np.where(a2, local, c),
            np.where(b2, local, m),
            np.where(a1, local, c),
            np.where(b1, local, m),
            np.where(history[1].any(axis=0), local, c),
            c ^ a1,
            c ^ a2,
            m ^ b1,
            m ^ b2,
            oracle,
        )
    )


def add(group, user, case, target, expected, history, answers, cost):
    n = len(target)
    m = n // 2
    stop = 3 * n // 4 if case == "return" else n
    row = group.setdefault("audit", Counter())
    jobs = np.arange(7, n, 4)
    row.update(streams=1, queries=n // 2, repeated=len(jobs), votes=cost, late=int(np.sum(jobs + 5 >= n)))
    for r in (0, 1):
        current = history[r]
        alerts = current.any(axis=0)
        exact = np.all(current == expected, axis=0)
        where = np.flatnonzero(exact[m:stop])
        ok = bool(expected[:, m].any() and not alerts[m - 1] and len(where) and where[0] < 24)
        clear = bool(ok and case == "return" and exact[stop - 1] and np.any(exact[stop : stop + 24]))
        group.setdefault("state" + str(r + 1), Counter()).update(
            flagged=int(alerts.sum()),
            misplaced=int((~exact).sum()),
            ever=int(alerts.any()),
            timely=int(ok),
            released=int(clear),
        )
    hit = answers == target
    for tag, slice_ in (("all", slice(None)), ("post", slice(m, None))):
        group.setdefault(tag, np.zeros(len(STRATEGIES), dtype=int))[:] += hit[:, slice_].sum(axis=1)
    group.setdefault("people", {}).setdefault(user, np.zeros(len(STRATEGIES) + 1, dtype=int))[:] += np.r_[
        n - m, hit[:, m:].sum(axis=1)
    ]
    require(np.array_equal(hit[-1], hit[0] | hit[4]), "pair ceiling")
    for k, b, d in ((1, 8, 11), (2, 6, 12)):
        diff = answers[b] != answers[d]
        require(not np.any(diff & (answers[0] != answers[4])), "not an arbitration difference")
        wins = diff & hit[d]
        loss = diff & hit[b]
        group.setdefault("extra" + str(k), Counter()).update(
            wins=int(wins[m:].sum()), losses=int(loss[m:].sum())
        )
    row.update(ticks=n, after=n - m)


def finish(cell):
    people = cell.pop("people")
    value = np.stack([people[i] for i in sorted(people)])
    require(
        value.shape == (15, 17)
        and cell["audit"]["ticks"] == 40800
        and np.array_equal(value[:, 1:].sum(0), cell["post"]),
        "population",
    )
    tests = {}
    for j in (0, 5, 3, 7):
        delta = value[:, 7] - value[:, j + 1]
        score = delta / value[:, 0]
        draws = np.random.default_rng(SEED).choice(score, (10000, 15))
        ci = np.percentile(draws.mean(axis=1), [2.5, 97.5])
        tests[STRATEGIES[j]] = dict(
            net=int(delta.sum()), mean=round(float(score.mean()), 12), ci95=ci.round(12).tolist()
        )
    cell["tests"] = tests
    for k, b, d in ((1, 8, 11), (2, 6, 12)):
        gap = cell["extra" + str(k)]
        require(cell["post"][d] - cell["post"][b] == gap["wins"] - gap["losses"], "extra decisions")
    for tag in ("all", "post"):
        cell[tag] = cell[tag].tolist()


def judge(groups):
    summary = {}
    for key, base in groups.items():
        if not key.endswith("/fixed"):
            continue
        name = key.removesuffix("/fixed")
        cases = [groups[name + "/" + k] for k in ("whole", "same", "other")]

        def above(control, rows, limit):
            return all(row["tests"][control]["ci95"][0] > limit for row in rows)

        relative = above("C", [base], -0.02) and above("P", cases, 0) and above("G", cases, 0)
        status = dict(
            relative=relative, specific=relative and above("M2", [base], -0.02) and above("M2", cases, 0)
        )
        for arm in ("state1", "state2"):
            status[arm] = base[arm]["flagged"] <= 408 and all(row[arm]["timely"] >= 882 for row in cases)
        summary[name] = status
    require(len(summary) == 8, "comparison")
    return summary


def evaluate(har, donor, ledger, folder):
    input_lock(har, donor, ledger)
    table = donors(har, donor)
    folder.mkdir(parents=True, exist_ok=False)
    out = folder / "events.jsonl.gz"
    groups = {}
    rows = steps = 0
    with (
        ledger.open(encoding="ascii") as original,
        out.open("xb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=4) as log,
    ):
        for key, labels, people, _ in examples(har, donor):
            side, rep, i, p, order = key
            n = len(labels)
            costs = np.random.default_rng([25122606, p, rep, i]).random((n, 5))
            seen = {}
            originals = {}
            for case in TRIALS:
                if case in CASES:
                    for past in people:
                        old = json.loads(next(original))
                        require(
                            old["key"] == list(key) and old["case"] == case and old["past"] == past,
                            "order",
                        )
                        originals[case, past] = old
                control = {"receiver": "whole", "sender": "fixed", "bad_probe": "fixed"}.get(case, case)
                expected = desired(n, int(labels[1]), case)
                target = labels ^ expected[labels, np.arange(n)]
                truth, _, one, bill = simulation(labels, control, costs)
                require(np.array_equal(truth, target), "original labels")
                for past in people:
                    old = originals[control, past]
                    prev = unpack(old["actions"], 11 * n).reshape(11, n)[:6].astype(int)
                    require(bill == old["paid"] and np.array_equal(one, unpack(old["reply"], n)), "bills")
                    if case == "bad_probe":
                        bad = one.copy()
                        bad[7] ^= 1
                        prev[5] = np.where(monitor(bad) & (bad[1] == prev[0, 1]), prev[4], prev[0])
                    anchors = table[side, rep, i, past]["answers"]
                    responses, charged = probe_answers(one, anchors, costs, expected, case)
                    require(charged == bill, "recheck budget")
                    status = states(responses)
                    action = routes(prev, status, target)
                    if case in ("fixed", "whole", "stale"):
                        seen[case, past] = (responses, status, action)
                    idx = np.arange(7, n, 4)
                    if case in ("masked", "receiver", "sender"):
                        source = {"masked": "fixed", "receiver": "stale", "sender": "whole"}[case]
                        q, h, a = seen[source, past]
                        require(
                            np.array_equal(status, h) and np.array_equal(q[idx], responses[idx]),
                            "probe equivalence",
                        )
                        if case != "sender":
                            use = [0, 1, 2, 3, 4, *range(6, 15)]
                            require(
                                np.array_equal(q, responses) and np.array_equal(action[use], a[use]),
                                "visibility",
                            )
                    row = groups.setdefault(f"{order}/{side}/{past}/{case}", {})
                    add(row, p, case, target, expected, status, action, bill)
                    record = [*key, past, case, n, bill, pack(responses), pack(status), pack(action)]
                    log.write((json.dumps(record, separators=(",", ":")) + "\n").encode("ascii"))
                    rows += 1
                    steps += n
            if rows % 13200 == 0:
                print("Probes", rows, steps, flush=True)
        require(
            not original.read() and rows == 79200 and steps == 3590400 and len(groups) == 88, "coverage"
        )
    for row in groups.values():
        finish(row)
    comparison = judge(groups)
    input_lock(har, donor, ledger)
    anchors = {"/".join(map(str, k)): v for k, v in table.items()}
    data = dict(
        protocol=PLAN,
        parent=PARENT,
        trace=sha(out),
        streams=rows,
        ticks=steps,
        anchors=anchors,
        methods=list(STRATEGIES),
        groups=groups,
        verdicts=comparison,
    )
    with (folder / "two-probes.json").open("x", encoding="ascii", newline="\n") as f:
        print(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
    print(
        "Groups passed",
        {
            k: sum(row[k] for row in comparison.values())
            for k in ("state1", "state2", "relative", "specific")
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "donor", "ledger", "folder"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    evaluate(args.har, args.donor, args.ledger, args.folder)
