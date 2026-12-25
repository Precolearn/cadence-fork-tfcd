"""Replay action-linked and misattributed feedback using a scalar virtual history."""

import argparse
import hashlib
import json
import tempfile
from itertools import product
from pathlib import Path

import numpy as np
from capacity_build import compile_variant
from check_disjoint import draw, parse
from check_late_audit import step
from check_recent_confirmation import checklist
from check_switch_direction import independent_paths
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture
from tfcd.session import AuditSession

LOCK = "73f707e3d80a2f1faa0761fbb168c5af5891210fbf40d7bb30d80438b7ef9575"
SOURCE = "24efc06471cf5a2729bcbb9004453cab99e3e5a1057ac629ed088eae91d8dd47"
MODES = [("A", "linked"), *product(("H", "CH", "CA"), ("linked", "raw", "once", "echo"))]
WORLDS = ["fixed", "fault", "lasting", "return"]
FIELDS = [
    "n",
    "right",
    "base",
    "swaps",
    "overrides",
    "miscredit",
    "mislabel",
    "proposals",
    "contexts",
    "actions",
    "improved",
    "tied",
    "worse",
    "state",
    "aligned",
    "minimum",
    "maximum",
]


def borrow(last, prior):
    if last < 42 or len(prior) >= last + 20:
        return False
    if sum(pair[0] for pair in prior[last - 40 : last - 20]) > 9:
        return False
    c = sum(pair[0] for pair in prior[-8:])
    h = sum(pair[1] for pair in prior[-8:])
    return c - 1 > 4 and c - 1 > h + 1


def shadow(lib, model, x, world, policy, link):
    records, _, reported = world
    agent = AuditSession(model, library=lib, guarded=True)
    teacher = None
    old = 0
    jump = -1
    first = None
    past = []
    events = []
    log = hashlib.sha256()
    for j in range(680):
        d = step(agent, x, teacher, j)
        log.update(d.raw)
        if d.context != old:
            jump = j
        old = d.context
        a = d.action
        h = int.from_bytes(d.raw[80:88], "little")
        q = records[j][6]
        local = h if policy in ("H", "CH") else a
        issued = a
        if j >= 60:
            issued = q if policy in ("CH", "CA") and borrow(jump, past) else local
        if a != issued and first is None:
            first = j
        source = a if link == "echo" or (link == "once" and first == j) else issued
        report = int(reported[j] == source)
        perceived = issued ^ (1 - report)
        teacher = (a ^ (1 - report)) if link == "raw" else perceived
        past.append((q == perceived, local == perceived))
        events.append(bytes([d.context, a, h, q, issued, report, perceived, int(a == teacher)]))
    log.update(step(agent, x, teacher, 680).raw)
    return events, log.digest(), hashlib.sha256(agent.checkpoint()).digest()


def summarize(path, ref, policy, world, cut):
    _, truth, reported = world
    items = path[0]
    base = 1 if policy.endswith("A") else 2
    score = gain = defaults = swaps = overrides = wrong = labels = policy_diff = contexts = changes = (
        aligned
    ) = 0
    for j in range(60, len(items)):
        row, old = items[j], ref[0][j]
        ctx, a, _, _, issued, _, answer, credit = row
        actual = truth[j]
        success = issued == actual
        score += success
        defaults += row[base] == actual
        swaps += issued != row[base]
        overrides += issued != a
        wrong += (a if credit else 1 - a) != reported[j]
        labels += answer != reported[j]
        policy_diff += a != old[1]
        contexts += ctx != old[0]
        changes += issued != old[4]
        gain += int(success) - int(old[4] == actual)
        aligned += success and cut < j <= cut + 20
    return [
        620,
        score,
        defaults,
        swaps,
        overrides,
        wrong,
        labels,
        policy_diff,
        contexts,
        changes,
        int(gain > 0),
        int(gain == 0),
        int(gain < 0),
        int(ref[2] != path[2]),
        aligned,
        gain,
        gain,
    ]


def study(lib, model, x, world, cut, stamp):
    main, _, reports = world
    permits = [entry[0] for entry in checklist(main, reports)]
    paired = {}
    world_hash = hashlib.sha256()
    result = []
    for policy, link in MODES:
        trace = shadow(lib, model, x, world, policy, link)
        events, frames, end = trace
        if link == "linked":
            paired[policy] = trace
            require(trace[1:] == paired["A"][1:], "internal state")
            for j, row in enumerate(events):
                initial = main[j]
                require(row[:4] == bytes([initial[0], *initial[4:7]]), "proposal")
                base = initial[5 if policy.endswith("H") and j >= 60 else 4]
                allowed = j >= 60 and policy in ("CH", "CA") and permits[j][0 if policy == "CH" else 8]
                require(row[4] == (initial[6] if allowed else base), "external readout")
        ref = paired[policy]
        for j, original in enumerate(ref[0]):
            require(events[j][:5] == original[:5], "unseen failure")
            if original[1] != original[4]:
                break
        else:
            require(trace == ref, "no overrides")
        world_hash.update(b"".join(events))
        world_hash.update(frames)
        world_hash.update(end)
        result.append(summarize(trace, ref, policy, world, cut))
    stamp.update(world_hash.digest())
    return result


def pool(trials):
    require(len(trials) == 60, "comparison size")
    columns = []
    for idx, _ in enumerate(MODES):
        values = [trial[idx] for trial in trials]
        row = [sum(items) for items in zip(*values, strict=True)]
        row[-2] = min(v[-2] for v in values)
        row[-1] = max(v[-1] for v in values)
        columns.append(row)
    return columns


def compare(lib, models, source, side, start):
    train = source[side][0]
    center, scale = train.mean(0), train.std(0)
    stamp = hashlib.sha256()
    trials = [{key: [] for key in WORLDS} for _ in range(2)]
    for rep, i, r, worlds, actual, first, second, signature in independent_paths(
        source, models, lib, side, [start, start + 1, start + 2]
    ):
        x, y, _ = draw(source[1 - side], 1 - side, rep, i, center, scale)
        require(np.array_equal(actual, y), "receiver")
        stamp.update(bytes.fromhex(signature))
        for key in WORLDS:
            cut = (first if r else second) if key == "return" else -100
            trials[r][key].append(study(lib, models[i], x, worlds[key], cut, stamp))
        if i == 19 and r:
            print("Validated", side, rep, flush=True)
    views = {}
    for r, groups in enumerate(trials):
        cells = {key: pool(records) for key, records in groups.items()}
        passed = {}
        for j, (policy, link) in enumerate(MODES):
            if not policy.startswith("C"):
                continue
            anchor = 1 if policy == "CH" else 0
            lead = min(group[j][1] - group[anchor][1] for group in cells.values())
            win = cells["return"][j][14] - cells["return"][anchor][14]
            passed[policy + "/" + link] = lead >= 0 and win > 0
        views[str(r)] = dict(counts=cells, passed=passed)
    return dict(cells=views, trace=stamp.hexdigest())


def verify(har, report):
    parent = ROOT / "research/evidence/confirmation-repeat.json"
    require(
        sha(parent) == SOURCE and sha(ROOT / "research/ATTRIBUTION_PROTOCOL.md") == LOCK, "frozen plan"
    )
    target = json.loads(parent.read_bytes())["har"]
    require(sha(har) == target, "source file")
    hashes = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["source"]
    source = list(parse(har))
    models = fixture()[0]
    checked = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in ["native", "dual64"]:
            lib = compile_variant(Path(tmp), name)
            for k in ["actor", "control"]:
                require(sha(Path(tmp) / name / "src" / (k + ".rs")) == hashes[name][k], "layout")
            for side in range(2):
                for stage, rep in [("known", 9), ("fresh", 57)]:
                    key = f"{name}/{side}/{stage}"
                    checked[key] = compare(lib, models, source, side, rep)
                    print("Audited", key, flush=True)
    expected = dict(
        schema="tfcd.attribution.v1",
        protocol=LOCK,
        parent=SOURCE,
        har=target,
        columns=FIELDS,
        runs=[p + "/" + m for p, m in MODES],
        streams=3840,
        paths=3840 * 13,
        ticks=680 * 3840 * 13,
        settlements=3840 * 13,
        views=checked,
    )
    stored = json.loads(report.read_bytes())
    for key, block in checked.items():
        require(block["trace"] == stored["views"][key]["trace"], "trace " + key)
        require(block["cells"] == stored["views"][key]["cells"], "table " + key)
    require(stored == expected, "schema")
    print("Verified 49,920 action and feedback histories.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("report", type=Path)
    inputs = parser.parse_args()
    verify(inputs.har, inputs.report)
