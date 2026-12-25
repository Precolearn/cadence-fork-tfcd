"""Action attribution on an immutable HAR stream. Never interact with a device."""

import argparse
import hashlib
import json
from pathlib import Path

import hard_eval
import numpy as np
from capacity_build import compile_variant
from choice_transfer_eval import batches
from context_lock_build import ROOT
from disjoint_eval import banks
from fault_eval import demand
from learning_eval import advance
from recent_confirmation_eval import uses
from switch_direction_eval import CASES, sequences

from tfcd.artifacts import digest, fixture, write
from tfcd.session import AuditSession

PLAN = "73f707e3d80a2f1faa0761fbb168c5af5891210fbf40d7bb30d80438b7ef9575"
PARENT = "24efc06471cf5a2729bcbb9004453cab99e3e5a1057ac629ed088eae91d8dd47"
STAGES = {"known": range(9, 12), "fresh": range(57, 60)}
RUNS = [("A", "linked")] + [
    (policy, link) for policy in ("H", "CH", "CA") for link in ("linked", "raw", "once", "echo")
]
FIELDS = (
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
)


def relay(a, i, label, mode, seen):
    """Evaluate the adopted action, then credit the proposer's previous action."""
    echo = mode == "echo" or (mode == "once" and not seen)
    reply = (a if echo else i) == label
    bit = reply if mode == "raw" or i == a else not reply
    return int(reply), i if reply else 1 - i, bool(bit)


def select(t, s, proposal, h, c, policy, course, backup):
    if t < 60 or policy == "A":
        return proposal
    default = proposal if policy == "CA" else h
    if policy == "H" or s < 42 or t - s >= 20 or course[s - 20] - course[s - 40] >= 10:
        return default
    votes = course[t] - course[t - 8]
    return c if votes >= 6 and votes - (backup[t] - backup[t - 8]) >= 3 else default


def trace(lib, model, x, donor, shown, policy, link):
    actor = AuditSession(model, library=lib, guarded=True)
    vote = [0]
    backup = [0]
    prev = 0
    last = -1
    override = False
    bit = None
    events = bytearray()
    digest0 = hashlib.sha256()
    for t, point in enumerate(x):
        d = advance(actor, point, bit, t, 0)
        digest0.update(d.raw)
        a, h, c = d.action, d.raw[80], int(donor[t])
        demand(d.local == (t < 2) and h <= 1, "guard changed")
        if d.context != prev:
            last = t
        prev = d.context
        i = select(t, last, a, h, c, policy, vote, backup)
        reply, label, bit = relay(a, i, int(shown[t]), link, override)
        vote.append(vote[-1] + int(c == label))
        base = a if policy in ("A", "CA") else h
        backup.append(backup[-1] + int(base == label))
        override |= a != i
        events.extend((d.context, a, h, c, i, reply, label, bit))
    last_decision = advance(actor, x[0], bit, len(x), 0)
    digest0.update(last_decision.raw)
    state = actor.checkpoint()
    packet = np.frombuffer(events, dtype="u1").reshape(-1, 8)
    return packet, digest0.digest(), hashlib.sha256(state).digest()


def metrics(path, paired, policy, truth, shown, focus):
    rows, _, state = path
    ref, _, before = paired
    base = 1 if policy in ("A", "CA") else 2
    sl = slice(60, None)
    ctx, a, _, _, i, _, y, credit = rows[sl].T
    correct = i == truth[sl]
    total = int(correct.sum())
    net = total - int((ref[sl, 4] == truth[sl]).sum())
    bad = credit != (a == shown[sl])
    false = y != shown[sl]
    v = [
        len(i),
        total,
        int((rows[sl, base] == truth[sl]).sum()),
        int((i != rows[sl, base]).sum()),
        int((i != a).sum()),
        int(bad.sum()),
        int(false.sum()),
        int((a != ref[sl, 1]).sum()),
        int((ctx != ref[sl, 0]).sum()),
        int((i != ref[sl, 4]).sum()),
        int(net > 0),
        int(net == 0),
        int(net < 0),
        int(state != before),
        int((rows[focus, 4] == truth[focus]).sum()),
        net,
        net,
    ]
    return v


def check_path(path, paired, baseline, expected, link):
    rows, frames, state = path
    ref = paired[0]
    hits = np.flatnonzero(ref[:, 1] != ref[:, 4])
    end = int(hits[0]) + 1 if hits.size else len(ref)
    demand(np.array_equal(rows[:end, :5], ref[:end, :5]), "premature divergence")
    if not hits.size:
        demand(np.array_equal(rows, ref) and path[1:] == paired[1:], "unexposed path")
    if link == "linked":
        demand((frames, state) == baseline[1:] and np.array_equal(rows[:, 4], expected), "credit drift")


def run_world(lib, model, x, world, focus):
    out, truth, shown = world
    flags = uses(out, shown)[0]
    paths = {}
    stats = []
    hashed = hashlib.sha256()
    for policy, link in RUNS:
        path = trace(lib, model, x, out[:, 6], shown, policy, link)
        rows, frames, state = path
        if link == "linked":
            paths[policy] = path
            base = out[:, 4 if policy in ("A", "CA") else 5]
            use = flags[:, 8 if policy == "CA" else 0] if policy.startswith("C") else False
            expected = np.where(use, out[:, 6], base)
            expected[:60] = out[:60, 4]
            demand(
                np.array_equal(rows[:, 0], out[:, 0]) and np.array_equal(rows[:, 1:4], out[:, 4:7]),
                "unaligned",
            )
        check_path(path, paths[policy], paths["A"], expected, link)
        hashed.update(rows.tobytes() + frames + state)
        row = metrics(path, paths[policy], policy, truth, shown, focus)
        demand(
            row[5] == (0 if link == "linked" else int(row[4] > 0) if link == "once" else row[4]), "owner"
        )
        demand(row[6] == (0 if link == "raw" else row[5]), "recipient")
        stats.append(row)
    return hashed.digest(), np.asarray(stats)


def reduce_paths(sequence):
    data = np.stack(sequence)
    total = data.sum(0)
    total[:, -2] = data[:, :, -2].min(axis=0)
    total[:, -1] = data[:, :, -1].max(axis=0)
    demand((total[:, 0] == 37200).all() and (total[:, 10:13].sum(1) == 60).all(), "sample count")
    for j, (name, link) in enumerate(RUNS):
        base = 0 if name in ("A", "CA") else 1
        right, local = total[j, 1:3]
        if link == "linked":
            demand(local == total[base, 1], "anchored baseline")
        demand(
            abs(right - local) <= total[j, 3] and (right - local - total[j, 3]) % 2 == 0, "swap balance"
        )
    return total.tolist()


def report(lib, models, data, side, stage, earlier):
    a, b = data[side], data[1 - side]
    u, w, _, _ = hard_eval.zscore(a[0], b[0])
    groups = ((u, *a[1:]), (w, *b[1:]))
    paths = [[[] for _ in CASES] for _ in range(2)]
    trace_sum = hashlib.sha256()
    for rep, i, r, worlds, z, mask, sign in sequences(lib, models, data, side, STAGES[stage]):
        _, (x, actual, _) = batches(groups, rep, i, side)
        demand(np.array_equal(z, actual), "receiver")
        trace_sum.update(bytes.fromhex(sign))
        for g, key in enumerate(CASES):
            focus = mask[:, 2 - r] if key == "return" else np.zeros(len(x), bool)
            stamp, stats = run_world(lib, models[i], x, worlds[key], focus)
            trace_sum.update(stamp)
            paths[r][g].append(stats)
        if i == 19 and r:
            print("Adopted", side, stage, rep, flush=True)
    cells = {}
    for r in range(2):
        results = {key: reduce_paths(paths[r][g]) for g, key in enumerate(CASES)}
        passing = {}
        for j, (policy, link) in enumerate(RUNS):
            if policy in ("CA", "CH"):
                base = 0 if policy == "CA" else 1
                good = all(row[j][1] >= row[base][1] for row in results.values())
                passing[policy + "/" + link] = (
                    good and results["return"][j][14] > results["return"][base][14]
                )
        if stage == "known":
            old = earlier[str(r)]["batches"][0]["worlds"]
            for key, block in results.items():
                for j, k in [(0, 1), (1, 2), (5, 5), (9, 6)]:
                    demand(block[j][1] == old[key][k], "prior replay")
                    if key == "return":
                        demand(block[j][14] == old["aligned"][k], "prior window")
        cells[str(r)] = dict(counts=results, passed=passing)
    return dict(cells=cells, trace=trace_sum.hexdigest())


def compute(har, folder):
    parent = ROOT / "research/evidence/confirmation-repeat.json"
    demand(digest(parent) == PARENT and digest(ROOT / "research/ATTRIBUTION_PROTOCOL.md") == PLAN, "plan")
    old = json.loads(parent.read_bytes())
    demand(digest(har) == old["har"], "HAR")
    checks = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["source"]
    folder.mkdir(exist_ok=False)
    sources = banks(har)
    models = fixture()[0]
    views = {}
    for name in ("native", "dual64"):
        lib = compile_variant(folder, name)
        demand(
            {k: digest(folder / name / "src" / (k + ".rs")) for k in ("actor", "control")}
            == checks[name],
            "layout",
        )
        for side in (0, 1):
            key = name + "/" + str(side)
            for stage in STAGES:
                views[key + "/" + stage] = report(lib, models, sources, side, stage, old["cells"][key])
                print("Compared", key, stage, flush=True)
    return dict(
        schema="tfcd.attribution.v1",
        parent=PARENT,
        protocol=PLAN,
        har=old["har"],
        runs=["/".join(pair) for pair in RUNS],
        columns=list(FIELDS),
        streams=3840,
        paths=49920,
        ticks=33945600,
        settlements=49920,
        views=views,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("folder", type=Path)
    opts = cli.parse_args()
    write(opts.folder / "attribution.json", compute(opts.har, opts.folder))
