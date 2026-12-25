"""Rebuild both device trials and independently sum the worst losses of each recipient."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_borrow_credit import branches, collect
from check_handset import SOURCE
from check_query_cost import prepare
from check_recipient import reconstruct
from check_settled_credit import account, include
from check_validity import ROOT, require, sha
from check_window_identity import read_archive

PROTOCOL = "2451c8260566beff22d31adb82de3a1b1804ed475d272b58254eeaad85a00258"
PRIOR = "52c082af2472d8c29436a5f18f33f6eb5af268283a2f4c59e50cd5ca2efcfd69"


def separate(data):
    x, y, p, reliable = data
    users = p - 1599
    for group in range(2):
        mask = reliable & (users >= 1) & (users <= 30) & (users % 2 == group)
        require(np.unique(users[mask]).tolist() == list(range(2 - group, 31, 2)), "population")
        yield x[mask], y[mask], users[mask]


def analyze(lines):
    people = [[0] * 6 for _ in range(30)]
    cells = [[0] * 4 for _ in range(32)]
    selected = defaultdict(list)
    for line, event in zip(lines, prepare(lines, draws=range(9, 33)), strict=True):
        code, cell, kind, phase, p, score, _ = event
        if kind != 3:
            continue
        people[p][0] += 1
        cells[cell][0] += 1
        if not include(code):
            continue
        people[p][1] += 1
        cells[cell][1] += 1
        if score > 0:
            people[p][2] += 1
            cells[cell][2] += 1
            if phase == 1:
                cells[cell][3] += 1
        selected[line[1:6]].append((line[7:9], event))
    setbacks = [0] * 30
    for path in selected.values():
        series = [ev for _, ev in sorted(path)]
        routes = branches("am", tuple((e[0], e[5] > 0) for e in series))
        results = [account(series, route)[1] for route in routes]
        for i in {entry[4] for entry in series}:
            total = results[0][i + 160]
            worst = min(r[i + 160] for r in results)
            people[i][3] += total
            people[i][5] += worst
            setbacks[i] = max(setbacks[i], total - worst)
    for record, diff in zip(people, setbacks, strict=True):
        record[4] = record[3] - diff
    covered = all(row[1] > 0 for row in cells + people)
    slices = dict(
        cells=cells,
        people=people,
        covered=covered,
        impossible=[j for j, x in enumerate(cells) if not x[3]],
    )
    expected = collect(lines)
    return dict(comparison=expected, returns=slices, passed=expected["passed"] and covered)


def verify(wisdm, folder):
    require(
        sha(ROOT / "research/WEAR_TRANSFER_PROTOCOL.md") == PROTOCOL
        and sha(ROOT / "research/evidence/borrow-credit.json") == PRIOR,
        "references",
    )
    sources = read_archive(wisdm)
    trace = dict(protocol=PROTOCOL, prior=PRIOR, source=SOURCE, draws=[9, 32], devices={})
    tests = {}
    for name in ("phone", "watch"):
        print("Verifying", name, flush=True)
        batch = sources[name][0]
        with TemporaryDirectory() as out:
            raw, flow = reconstruct(Path(out), batch, range(9, 33), loader=separate)
        with gzip.open(folder / (name + ".bin.gz")) as f:
            require(f.read(len(raw) + 1) == raw and len(raw) % 19 == 0, "replayed decisions")
        counts = [[list(y).count(k) for k in (0, 1)] for _, y, _ in separate(batch)]
        trace["devices"][name] = dict(
            streams=15360,
            ticks=15360 * 680,
            wire=flow,
            events=len(raw) // 19,
            disputes=hashlib.sha256(raw).hexdigest(),
            counts=counts,
        )
        groups = [[], []]
        for offset in range(0, len(raw), 19):
            groups[raw[offset]].append(raw[offset : offset + 19])
        tests[name] = {}
        for key, rows in zip(("native", "dual64"), groups, strict=True):
            tests[name][key] = analyze(rows)
    require(trace == json.loads((folder / "trace.json").read_bytes()), "trial metadata")
    expected = dict(
        schema="tfcd.wear-transfer.v1",
        trace=trace,
        devices=tests,
        passed=all(r["passed"] for v in tests.values() for r in v.values()),
    )
    require(expected == json.loads((folder / "wear-transfer.json").read_bytes()), "device outcomes")
    print("Verified device inputs, route choices, reply trees, coverage and per-person margins.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wisdm", type=Path)
    parser.add_argument("folder", type=Path)
    verify(**vars(parser.parse_args()))
