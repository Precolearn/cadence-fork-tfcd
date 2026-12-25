"""Independently replay disjoint groups, enumerate every threshold table and audit transfer."""

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from capacity_build import compile_variant
from check_context_lock import votes
from check_disjoint import draw, parse
from check_late_audit import step
from check_validity import ROOT, require, sha
from check_vote_strength import replay, scalar_margin

from tfcd.artifacts import fixture
from tfcd.session import AuditSession

PLAN = "913d957ff1a52dad04b9461c97acd12ae2fac117e69e1620803ae00abd2273fd"
PARENT = "d76ac1e1d17bc4accf3faa2f06a1a6f7eee3478ae1b90ad6581073aff21ad1d6"
ORDER = ["A", "H", "knn48", "knn64", "strong", "three", "plain", "group", "C", "M", "C3", "M3"]


def enumerate_tables(matrices):
    shapes = np.array(list(combinations_with_replacement(range(-1, 7), 7)))
    require(shapes.shape == (3432, 7), "table count")
    policies = (shapes[:, :, None] >= np.arange(7)).reshape(len(shapes), 49).astype(int)
    scores = policies @ matrices.reshape(-1, 49).T
    return shapes[scores.argmax(axis=0)].tolist()


def derive(sources):
    counts = Counter()
    for row in sources:
        for y, a, h, _, _, u, v, d in row[60:]:
            if a != h:
                counts[d + 3, min(u * 2 // 1000000, 6), min(v * 2 // 1000000, 6)] += 1 if a == y else -1
    grid = np.zeros((8, 7, 7), dtype=int)
    for (k, i, j), n in counts.items():
        grid[k, i, j] = n
        grid[7, i, j] += n
    all_tables = enumerate_tables(grid)
    return dict(plain=all_tables[-1], group=all_tables[:-1])


def alternate(y, points):
    return y ^ ((np.arange(680)[:, None] >= points).sum(axis=1) % 2)


def frozen(lib, m, x, y, q):
    session = AuditSession(m, library=lib, guarded=True)
    for t in range(681):
        choice = step(session, x, y[t - 1] if t else None, t)
    state = AuditSession.restore(m, session.checkpoint(), library=lib)
    before = state.checkpoint()
    results = bytes(state.recall(point, choice.context) for point in q)
    require(before == state.checkpoint(), "mutation")
    return results


def ref_scores(x, y, other):
    return list(votes(x, y, other, lengths=(48, 64)))


def raw_actions(entries, c, m, table):
    y, a, h, k48, k64, u, v, d = np.asarray(entries, dtype=int).T
    flags = np.minimum(6, np.vstack([u, v]) // 500000)
    plain = np.asarray(table["plain"])[flags[0]] >= flags[1]
    group = np.asarray(table["group"])[d + 3, flags[0]] >= flags[1]

    def recent(candidate):
        correct = (candidate == y).astype(int)
        advantage = correct - (h == y).astype(int)
        advantage[:2] = 0
        score = np.convolve(advantage, [0, 1, 1, 1])[: len(y)]
        return np.where(score > 0, candidate, h)

    c = np.frombuffer(c, dtype=np.uint8).copy()
    m = np.frombuffer(m, dtype=np.uint8).copy()
    c[:2] = m[:2] = h[:2]
    require(np.array_equal(recent(a), np.where(d > 0, a, h)), "recent history")
    actions = np.column_stack(
        [
            a,
            h,
            k48,
            k64,
            np.where(u > v, a, h),
            recent(a),
            np.where(plain, a, h),
            np.where(group, a, h),
            c,
            m,
            recent(c),
            recent(m),
        ]
    )
    return actions.astype("u1")


def audit_cell(replays):
    users = {}
    phases = {k: np.zeros(13, dtype=int) for k in ("warm", "post", "enter", "return", "onset")}
    comparisons = {(7, 1): [0, 0], (7, 0): [0, 0], (10, 1): [0, 0], (11, 1): [0, 0]}
    traces = []
    for stamp, people, points, actions, y in replays:
        h = hashlib.sha256(bytes.fromhex(stamp))
        h.update(bytes(people.tolist()))
        for p in points:
            h.update(int(p).to_bytes(2, "little"))
        h.update(actions.tobytes())
        traces.append(h.hexdigest())
        scores = np.column_stack([np.ones(680, dtype=int), actions == y[:, None]])
        phases["warm"] += scores[:60].sum(axis=0)
        phases["post"] += scores[60:].sum(axis=0)
        for i, t in enumerate(points):
            sub = scores[t : t + 20].sum(axis=0)
            phases["return" if i % 2 else "enter"] += sub
            phases["onset"] += sub
        for p in np.unique(people):
            users.setdefault(str(int(p)), np.zeros(13, dtype=int))[:] += scores[60:][
                people[60:] == p
            ].sum(axis=0)
        for (s, t), pair in comparisons.items():
            diff = scores[60:, s + 1] - scores[60:, t + 1]
            pair[0] += int((diff > 0).sum())
            pair[1] += int((diff < 0).sum())
    require(len(users) == 15 and sum(int(v[0]) for v in users.values()) == 37200, "subjects")
    counts = phases["post"].tolist()
    checks = dict(
        transfer=counts[8] >= max(counts[1:5]),
        frozen=counts[11] >= max(counts[2], counts[12]),
        beats_local=counts[11] > counts[2],
    )
    return dict(
        traces=traces,
        phases={k: v.tolist() for k, v in phases.items()},
        users={k: v.tolist() for k, v in users.items()},
        comparisons={ORDER[i] + "-" + ORDER[j]: v for (i, j), v in comparisons.items()},
        **checks,
    )


def verify_direction(lib, models, groups, side):
    center = groups[side][0].mean(axis=0)
    scale = groups[side][0].std(axis=0)
    sources = []
    supply = []
    recipients = []
    for rep in range(3):
        for i, model in enumerate(models):
            x, y, owners = draw(groups[side], side, rep, i, center, scale)
            q, z, p = draw(groups[1 - side], 1 - side, rep, i, center, scale)
            require(not set(owners) & set(p), "people leaked")
            c = frozen(lib, model, x, y, q)
            marks = []
            for r, labels in enumerate((y, alternate(y, [160, 300, 420, 560]))):
                refs = ref_scores(x, labels, q if r == 0 else q[:0])
                if r == 0:
                    m = bytes(map(int, refs[1][1]))
                stamp, entries = replay(
                    model, lib, x, labels, [ref[0] for ref in refs], scalar_margin(x, labels), None
                )
                sources.append(entries)
                marks.append(stamp)
            supply.append(hashlib.sha256(bytes.fromhex("".join(marks)) + c + m).hexdigest())
            offsets = np.random.default_rng([25122617, side, rep, i]).integers(33, size=4)
            bounds = offsets + np.array([144, 284, 404, 544])
            recipients.append((model, q, z, p, bounds, c, m))
    require(len(sources) == 120, "source count")
    table = derive(sources)
    worlds = {}
    for world in ("fixed", "reversing"):
        rows = []
        for model, x, y, owners, points, c, m in recipients:
            labels = y if world == "fixed" else alternate(y, points)
            refs = [a for a, _ in ref_scores(x, labels, x[:0])]
            mark, entries = replay(model, lib, x, labels, refs, scalar_margin(x, labels), None)
            actions = raw_actions(entries, c, m, table)
            rows.append((mark, owners, points, actions, labels))
        worlds[world] = audit_cell(rows)
    return dict(table=table, sources=supply, worlds=worlds)


def verify(har, report):
    root = ROOT / "research"
    require(
        sha(root / "CHOICE_TRANSFER_PROTOCOL.md") == PLAN
        and sha(root / "evidence/vote-strength.json") == PARENT,
        "plan",
    )
    prior = json.loads((root / "evidence/capacity.json").read_bytes())
    require(sha(har) == prior["har"], "sensor archive")
    data = list(parse(har))
    models = fixture()[0]
    table = {}
    recorded = json.loads(report.read_bytes())
    with tempfile.TemporaryDirectory() as name:
        for kind in ("native", "dual64"):
            library = compile_variant(Path(name), kind)
            require(
                {k: sha(Path(name) / kind / "src" / (k + ".rs")) for k in ("control", "actor")}
                == prior["source"][kind],
                "native sources",
            )
            for side in (0, 1):
                key = kind + "/" + str(side)
                item = verify_direction(library, models, data, side)
                original = recorded["directions"][key]
                for field in ("table", "sources", "worlds"):
                    require(item[field] == original[field], key + " " + field)
                table[key] = item
                print("Verified", key, flush=True)
    expected = dict(
        schema="tfcd.choice-transfer.v1",
        protocol=PLAN,
        parent=PARENT,
        har=sha(har),
        streams=960,
        ticks=652800,
        columns=["n", *ORDER],
        directions=table,
    )
    require(expected == recorded, "transfer summary")
    print("Checked both directions and all 960 streams independently")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    verify(args.har, args.report)
