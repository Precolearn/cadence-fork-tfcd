"""Independently reconstruct recipient disagreements and compare equal-size selections."""

import argparse
import gzip
import hashlib
import json
import tempfile
from collections import defaultdict, deque
from fractions import Fraction
from pathlib import Path

import numpy as np
from capacity_build import compile_variant
from check_choice_transfer import ref_scores
from check_disjoint import draw, parse
from check_switch_direction import independent_paths
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

PROTOCOL = "5c7c7d258414238532c861372eda6260cb1011b084dc821f7b0c111569d7ebf1"
PREVIOUS = "24efc06471cf5a2729bcbb9004453cab99e3e5a1057ac629ed088eae91d8dd47"
NAMES = ["CH", "direction", "robust", "actor", "donor", "local48", "seen", "personal"]
WORLDS = ["fixed", "fault", "lasting", "return", "aligned", "away"]
FIELDS = [
    "arm",
    "side",
    "rep",
    "model",
    "initial",
    "world",
    "phase",
    "high",
    "low",
    "owner",
    "y",
    "a",
    "h",
    "c",
    "m",
    "k",
    "seen",
    "personal8",
    "direction8",
]


def decisions(records, shown, owners, near, c, d, r):
    history = deque(maxlen=8)
    for j, record in enumerate(records):
        _, _, old, _, a, h, q, m = record[:8]
        p = owners[j]
        if j >= 60 and old and q != h:
            num = sum(choice == y for _, choice, _, y in history)
            alt = sum(local == y for _, _, local, y in history)
            if num > 5 and num > alt + 2:
                seen = personal = same = 0
                for owner, candidate, base, y in history:
                    gain = (1 if candidate == y else 0) - (1 if base == y else 0)
                    if p == owner:
                        seen += 1
                        personal += gain
                    if candidate == q and base == h:
                        same += gain
                when = 0
                if c < j <= c + 20:
                    when = 1 if r else 2
                if d < j <= d + 20:
                    when = 2 if r else 1
                yield j, when, int(p), a, h, q, m, int(near[j]), seen, personal, same
        history.append((p, q, h, shown[j]))


def reconstruct(folder, har, repetitions=range(9, 57), *, origin=0, loader=parse):
    require(origin % 24 == 0 and origin >= 0, "draw cycle")
    require(all(origin + 8 < rep < origin + 256 for rep in repetitions), "draw range")
    sources = list(loader(har))
    models = fixture()[0]
    log = hashlib.sha256()
    tape = bytearray()
    count = 0
    hashes = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["source"]
    for arm, name in enumerate(("native", "dual64")):
        lib = compile_variant(folder, name)
        for k in ["actor", "control"]:
            require(sha(folder / name / "src" / (k + ".rs")) == hashes[name][k], "source")
        for side in [0, 1]:
            train = sources[side][0]
            mean, std = train.mean(0), train.std(0)
            for rep, i, r, worlds, z, c, d, sig in independent_paths(
                sources, models, lib, side, repetitions
            ):
                x, y, p = draw(sources[1 - side], 1 - side, rep, i, mean, std)
                require(np.array_equal(y, z), "receiver")
                log.update(bytes.fromhex(sig))
                for g, case in enumerate(WORLDS[:4]):
                    records, truth, shown = worlds[case]
                    k = bytes(map(int, ref_scores(x, np.array(shown), x[:0])[0][0]))
                    log.update(k)
                    for j, phase, owner, a, h, q, m, v, n, self_net, u in decisions(
                        records, shown, p, k, c, d, r
                    ):
                        tape.extend(bytes([arm, side, rep - origin, i, r, g, phase]))
                        tape.extend(j.to_bytes(2, "big"))
                        tape.extend(bytes([owner, truth[j], a, h, q, m, v, n, 8 + self_net, 8 + u]))
                    count += 1
                if i == 19 and r and rep % 6 == 2:
                    print("Rebuilt", name, side, rep, count, flush=True)
    require(count == 2 * 2 * len(repetitions) * 20 * 2 * 4, "streams")
    return bytes(tape), log.hexdigest()


def advantage(contingency):
    """Difference from random selection by comparing kept wins to skipped wins."""
    numerator = Fraction()
    for selected_good, selected_bad, omitted_good, omitted_bad in contingency:
        size = selected_good + selected_bad + omitted_good + omitted_bad
        if size:
            numerator += Fraction(2 * (selected_good * omitted_bad - selected_bad * omitted_good), size)
    return round(1000 * numerator)


def audit(lines):
    by_cell = [[0] * 8 for _ in range(32)]
    people = [[0] * 8 for _ in range(30)]
    strata = {k: [[[0, 0] for _ in range(4)] for _ in range(3)] for k in ["all", "16"]}
    parts = defaultdict(lambda: [[0, 0, 0, 0] for _ in NAMES])
    n = [0] * 8
    for row in lines:
        _, side, rep, _, initial, _, period, _, _, p, y, a, h, c, m, k, seen, personal, direction = row
        require(c != h and 0 < p < 31 and p % 2 == 1 - side, "eligibility")
        offset = rep - 9 if rep < 33 else rep - 33
        group = 8 * (2 * side + initial) + offset // 3
        win = c == y
        sign = 1 if win else -1
        tests = (True, direction > 8, direction > 10, a == c, m == c, k == c, seen != 0, personal >= 9)
        for j, keep in enumerate(tests):
            parts[group, p, period][j][(0 if keep else 2) + int(not win)] += 1
            if keep:
                by_cell[group][j] += sign
                people[p - 1][j] += sign
                n[j] += 1
        band = 0 if direction < 8 else 1 if direction == 8 else 2 if direction < 11 else 3
        for key in ["all", "16"] if p == 16 else ["all"]:
            item = strata[key][min(seen, 2)][band]
            item[0] += 1
            item[1] += sign
    totals = []
    for j in range(8):
        d = sum(row[j] for row in people)
        require(d == sum(row[j] for row in by_cell), "totals")
        totals.append([n[j], d, advantage(v[j] for v in parts.values())])
    return dict(methods=totals, people=people, by_cell=by_cell, strata=strata)


def recount(data):
    groups = defaultdict(list)
    for offset in range(0, len(data), 19):
        item = data[offset : offset + 19]
        arm, _, rep, _, _, g, w = item[:7]
        require(len(item) == 19 and 9 <= rep < 57 and g < 4, "record")
        groups[arm, rep > 32, g].append(item)
        if g == 3 and w:
            groups[arm, rep > 32, 3 + w].append(item)
    views = {}
    for code, arm in enumerate(["native", "dual64"]):
        for new, stage in enumerate(["known", "fresh"]):
            info = {key: audit(groups[code, new, g]) for g, key in enumerate(WORLDS)}
            passed = []
            for j in range(8):
                good = 0
                for cell in range(32):
                    net = [info[w]["by_cell"][cell][j] for w in WORLDS]
                    good += int(not any(x < 0 for x in net[:4]) and net[4] > 0)
                passed.append(good)
            back = info["return"]
            stats = back["methods"]
            ok = passed[1] == 32 and stats[1][1] >= stats[0][1] and stats[1][2] > 0
            ok = ok and all(row[1] >= 0 for row in back["people"])
            views[arm + "/" + stage] = dict(windows=info, passed=passed, primary=ok)
    return views


def verify(har, report, archive):
    parent = ROOT / "research/evidence/confirmation-repeat.json"
    require(sha(parent) == PREVIOUS and sha(ROOT / "research/RECIPIENT_PROTOCOL.md") == PROTOCOL, "plan")
    source = json.loads(parent.read_bytes())["har"]
    require(sha(har) == source, "HAR")
    with tempfile.TemporaryDirectory() as tmp:
        tape, history = reconstruct(Path(tmp), har)
    if archive is not None:
        with gzip.open(archive, "rb") as f:
            require(f.read(len(tape) + 1) == tape, "disagreements")
    result = dict(
        schema="tfcd.recipient.v1",
        protocol=PROTOCOL,
        parent=PREVIOUS,
        har=source,
        methods=NAMES,
        columns=FIELDS,
        totals=["used", "gain", "above_random_milli"],
        streams=30720,
        ticks=680 * 30720,
        events=len(tape) // 19,
        disputes=hashlib.sha256(tape).hexdigest(),
        trace=history,
        views=recount(tape),
    )
    saved = json.loads(report.read_bytes())
    for k in result:
        require(result[k] == saved[k], k)
    require(saved == result, "additional keys")
    print("Verified all matched disagreements and recipient totals.", result["events"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("archive", type=Path, nargs="?")
    args = parser.parse_args()
    verify(args.har, args.report, args.archive)
