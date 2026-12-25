"""Independently rebuild held-out trials, including every one-fault branch and actual recipient."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from check_borrow_credit import branches
from check_disjoint import parse
from check_handset import SOURCE
from check_query_cost import prepare
from check_recipient import reconstruct
from check_settled_credit import account, include, recount
from check_validity import ROOT, require, sha
from check_wear_transfer import separate
from check_window_identity import read_archive
from har_eval import SHA

PLAN = "8bc5f735239133cd5d549883becf24d32a6a9cb5e2b503c89692849cf3f1e3e7"
PRIOR = "52c082af2472d8c29436a5f18f33f6eb5af268283a2f4c59e50cd5ca2efcfd69"
OPTIONS = ("am", "first", "narrow", "open", "same_first", "started", "withdraw")


def tail(bank):
    features, labels, owner, keep = bank
    people = owner - 1629
    for n in (0, 1):
        valid = (owner > 1629) & keep & (people % 2 == n)
        require(set(people[valid]) == set(range(2 - n, 22, 2)), "unseen panel")
        yield features[valid], labels[valid], people[valid]


def offers(path, policy):
    earlier = False
    for event in path:
        key = event[0]
        a, m, k, d = (bool(key & (1 << v)) for v in range(4))
        trigger = not k and a and (m or d)
        if policy in ("am", "first"):
            eligible = include(key)
        else:
            restored = policy == "open" or (policy != "narrow" and earlier)
            eligible = trigger or (not k and not a and m and d and restored)
        if eligible:
            yield event
        if trigger:
            earlier = True


def alternatives(method, inputs):
    q = {"am": "am", "first": "first", "same_first": "first"}.get(method, "any")
    paths = branches(q, inputs)
    if method != "withdraw":
        return paths
    return [tuple((int(take and cost != 0), cost) for take, cost in trial) for trial in paths]


def personal(routes, mode, size):
    base = [0] * size
    worst = [0] * size
    all_loss = [0] * size
    groups = [0] * 32
    counts = [0] * size
    positive = 0
    for route in routes:
        if route[0][2] != 3:
            continue
        seq = tuple((e[0], e[5] > 0) for e in route)
        payments = [account(route, path)[1] for path in alternatives(mode, seq)]
        for _, cell, _, _, person, advantage, _ in route:
            counts[person] += 1
            groups[cell] += 1
            positive += int(advantage > 0)
        for j in {e[4] for e in route}:
            truth = payments[0][j + 160]
            diff = truth - min(t[j + 160] for t in payments)
            base[j] += truth
            worst[j] = max(worst[j], diff)
            all_loss[j] += diff
    single = [n - w for n, w in zip(base, worst, strict=True)]
    multiple = [n - w for n, w in zip(base, all_loss, strict=True)]
    return dict(people=counts, cells=groups, positive=positive), dict(
        clean=base, single=single, stream=multiple
    )


def verify_group(raw, size, draws):
    data = prepare(raw, draws=draws)
    target = sum(row[5] for row in data if row[2] == 3)
    tasks = defaultdict(list)
    for line, record in zip(raw, data, strict=True):
        require(line[9] <= size, "unregistered subject")
        tasks[line[1:6]].append((line[7:9], record))
    ordered = []
    for subset in tasks.values():
        require(len({pair[0] for pair in subset}) == len(subset), "duplicated time")
        ordered.append([entry for _, entry in sorted(subset)])
    methods = {}
    for mode in OPTIONS:
        routes = [part for run in ordered if (part := list(offers(run, mode)))]
        summary = recount(routes, target, len(raw), mode, branches=alternatives)
        visits, by_person = personal(routes, mode, size)
        for scenario, stats in summary["risk"].items():
            stats["protected"] -= 30 - size
            stats["minimum"] = min(by_person[scenario])
            require(stats["protected"] == sum(x >= 0 for x in by_person[scenario]), "participant totals")
        methods[mode] = dict(**summary, coverage=visits, individual=by_person)
    main = methods["started"]
    reference = methods["first"]["risk"]["single"]["votes"]
    status = main["risk"]["single"]
    saving = reference - status["votes"]
    represented = all(main["coverage"]["people"]) and all(main["coverage"]["cells"])
    positive = main["return_direct"][0] > main["return_direct"][1]
    tests = (
        represented
        and positive
        and status["passed"]
        and not main["violating_paths"]
        and saving * 10 >= reference
    )
    return dict(events=len(raw), required=target, size=size, saved=saving, methods=methods, passed=tests)


def verify(har, wisdm, folder):
    require(
        sha(ROOT / "research/QUALIFIED_CHECK_PROTOCOL.md") == PLAN
        and sha(ROOT / "research/evidence/borrow-credit.json") == PRIOR
        and sha(har) == SHA
        and sha(wisdm) == SOURCE,
        "inputs",
    )
    devices = read_archive(wisdm)
    stamp = dict(protocol=PLAN, prior=PRIOR, har=SHA, wisdm=SOURCE)
    meta = {}
    reports = {}
    for label in ("har-345", "har-369", "phone", "watch", "phone-new", "watch-new"):
        print("Reconstructing", label, flush=True)
        if label.startswith("har"):
            first = int(label.split("-")[1])
            data, reader = har, parse
            size, shift = 30, first - 9
        else:
            first, shift = 33, 0
            data = devices[label.split("-")[0]][0]
            size, reader = (21, tail) if label.endswith("-new") else (30, separate)
        with TemporaryDirectory() as tmp:
            ledger, wire = reconstruct(
                Path(tmp), data, range(first, first + 24), origin=shift, loader=reader
            )
        with gzip.open(folder / (label + ".bin.gz")) as f:
            require(len(ledger) % 19 == 0 and f.read(len(ledger) + 1) == ledger, "device ledger")
        meta[label] = dict(
            streams=15360,
            ticks=680 * 15360,
            draws=[first, first + 23],
            population=size,
            origin=shift,
            wire=wire,
            events=len(ledger) // 19,
            disputes=hashlib.sha256(ledger).hexdigest(),
        )
        rows = [[], []]
        for i in range(0, len(ledger), 19):
            rows[ledger[i]].append(ledger[i : i + 19])
        reports[label] = {
            k: verify_group(lines, size, range(first - shift, first + 24 - shift))
            for k, lines in zip(("native", "dual64"), rows, strict=True)
        }
    trace = dict(selection=stamp, trials=meta)
    require(
        stamp == json.loads((folder / "selection.json").read_bytes())
        and trace == json.loads((folder / "trace.json").read_bytes()),
        "cohorts",
    )
    ok = all(v["passed"] for d in reports.values() for v in d.values())
    expected = dict(
        schema="tfcd.qualified-check.v1", protocol=PLAN, trace=trace, trials=reports, passed=ok
    )
    require(expected == json.loads((folder / "qualified-check.json").read_bytes()), "cross-check")
    print("Rebuilt all six panels and verified admission times, single failures and individual gains.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "wisdm", "folder"):
        p.add_argument(key, type=Path)
    verify(**vars(p.parse_args()))
