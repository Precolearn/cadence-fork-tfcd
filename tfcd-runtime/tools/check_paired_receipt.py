"""Independently reconstruct the receipt set and branch on every still-possible wrong reply."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from check_deferred_check import audit, histories
from check_qualified_check import offers
from check_query_cost import prepare
from check_validity import ROOT, require, sha

PLAN = "d9df2365a85772d2ee4437e7aebf95fa8312fe2a97b6b4684f12b5378b2f27c1"
PARENT = "d80694ec7d26988ee4569847b62fd6f619e4b9e2e8f1ef34ecaa6e171d5ce933"
STYLES = [
    "original",
    "replace-1",
    "replace-4",
    "replace-8",
    "replace-32",
    "skip-1",
    "skip-4",
    "skip-8",
    "skip-32",
    "early-1",
    "early-4",
    "early-8",
    "early-32",
]
LIMITED = ("original", "replace-1", "skip-1")


def branches(rule, run):
    if rule == "original":
        return histories(rule, run)
    name, offset = rule.split("-")

    def ask(state, index):
        bad, claims = state
        correct = bool(run[index][1])
        for result in (correct,) if bad else (correct, not correct):
            observed = (*claims.get(index, ()), result)
            require(len(observed) <= 2, "too many receipts")
            yield result, (bad or result != correct, {**claims, index: observed})

    def walk(path, state):
        i = len(path)
        claims = state[1]
        used = {j for j, s in enumerate(path) if s[0]}
        yes = {j for j in used if j in claims and all(claims[j])}
        single = any(len(claims[j]) == 1 for j in yes)
        found = any(len(set(seq)) > 1 for seq in claims.values())
        room = 2 * len(yes) - len(used) - 2 * int(single and not found)
        require(0 <= room <= sum(1 if run[j][1] else -1 for j in used), "wrong reserve")
        if i == len(run):
            yield path
            return
        if room:
            yield from walk((*path, (1, 0, 0, None)), state)
            return
        candidates = sorted(j for j in used if j not in claims and run[j][0] + int(offset) <= run[i][0])
        previous = candidates[0] if candidates and not (single or found) else None
        if name == "early" and previous is not None:
            for credited, updated in ask(state, previous):
                for support, after in ask(updated, i):
                    if credited or not support:
                        yield from walk((*path, (int(support), 1, 1, previous)), after)
                    else:
                        for sure, final in ask(after, i):
                            yield from walk((*path, (int(sure), 2, 1, previous)), final)
            return
        for truth, after in ask(state, i):
            if not truth or found or single:
                yield from walk((*path, (int(truth), 1, 0, None)), after)
            elif previous is None:
                for accept, updates in ask(after, i):
                    yield from walk((*path, (int(accept), 2, 0, None)), updates)
            else:
                for settled, changes in ask(after, previous):
                    if settled or name == "skip":
                        yield from walk((*path, (int(settled), 1, 1, previous)), changes)
                    else:
                        for accept, final in ask(changes, i):
                            yield from walk((*path, (int(accept), 2, 1, previous)), final)

    return list(walk((), (False, {})))


def independent(rows, meta, control, policies):
    table = audit(rows, meta, control, policies=policies, branch=branches)
    for status in table["methods"].values():
        status["strict_saving"] = (
            status["candidate"] and status["risk"]["single"]["votes"] < table["original"]
        )
    signals = prepare(
        rows, draws=range(meta["draws"][0] - meta["origin"], meta["draws"][1] - meta["origin"] + 1)
    )
    chains = defaultdict(list)
    for raw, entry in zip(rows, signals, strict=True):
        chains[raw[1:6]].append((entry[0], int.from_bytes(raw[7:9], "big"), entry[5] > 0))
    changed = dict.fromkeys(policies, 0)
    for path in chains.values():
        ordered = sorted(path, key=lambda k: k[1])
        seq = [(t, bit) for _, t, bit in offers(ordered, "started")]
        if not seq:
            continue
        baseline = histories("original", seq)[0]
        for style in policies:
            clean = branches(style, seq)[0]
            changed[style] += sum(a[0] != b[0] for a, b in zip(baseline, clean, strict=True))
    return dict(**table, changed=changed)


def split_rows(raw):
    require(len(raw) % 19 == 0 and max(raw[::19]) <= 1, "records")
    split = [[], []]
    for i in range(0, len(raw), 19):
        split[raw[i]].append(raw[i : i + 19])
    return zip(("native", "dual64"), split, strict=True)


def verify(folder, report):
    root = ROOT / "research"
    old = root / "evidence/deferred-check.json"
    inputs = root / "evidence/qualified-check.json"
    require(
        sha(root / "PAIRED_RECEIPT_PROTOCOL.md") == PLAN
        and sha(old) == PARENT
        and sha(inputs) == json.loads(old.read_bytes())["parent"],
        "inputs",
    )
    prior = json.loads(inputs.read_bytes())
    panels = {}
    n = 0
    for name, meta in prior["trace"]["trials"].items():
        with gzip.open(folder / (name + ".bin.gz"), "rb") as f:
            raw = f.read(meta["events"] * 19 + 1)
        require(
            len(raw) == meta["events"] * 19 and hashlib.sha256(raw).hexdigest() == meta["disputes"],
            "data",
        )
        n += meta["events"]
        panels[name] = {
            arm: independent(rows, meta, prior["trials"][name][arm], STYLES)
            for arm, rows in split_rows(raw)
        }
        print(name, "audited", flush=True)
    require(
        n == 114035
        and json.loads(report.read_bytes())
        == dict(
            schema="tfcd.paired-receipt.v1",
            protocol=PLAN,
            parent=PARENT,
            primary="replace-1",
            panels=panels,
        ),
        "tables",
    )
    print("Verified 12 panels and the cost of replacing a repeated check by a past outcome.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("report", type=Path)
    verify(**vars(cli.parse_args()))
