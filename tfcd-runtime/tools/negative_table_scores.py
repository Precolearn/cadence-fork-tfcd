"""Score every truth table on the two predeclared challenges and compare earlier policies."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import hard_eval as hard
import numpy as np
from fault_eval import demand, save
from live_context_eval import ROOT, train_data
from negative_table_eval import CODE, CONFIRM, CUTS, DESIGN, LETTERS, ORDER, PARENT, PLAN, SOURCE, shifted
from switch_confirm_eval import windows

from tfcd.artifacts import digest

PRIOR = ROOT / "research/evidence/write-reasons.json"
ANCHOR = "bbef84e5e40e29bd33e415f073b7bdeddc34a11d871ab7e217b18857213e2735"
WORLDS = ("fixed", "reversing")
FIELD = [
    "fault",
    "hits",
    "requests",
    "accepted",
    "retained",
    "first",
    "second",
    "third",
    "fourth",
    "drop1",
    "drop2",
    "drop3",
    "drop4",
]


def read_archive(folder, har):
    path = folder / "decisions.gz"
    info = json.loads((folder / "inputs.json").read_bytes())
    demand(digest(CONFIRM) == PARENT and digest(DESIGN) == PLAN and digest(SOURCE) == CODE, "study")
    with gzip.open(path, "rb") as f:
        late = f.read(256 * 2 * 596)
        rows = f.read(20 * 2 * 256 * 86)
        demand(not f.read(1) and len(late) == 305152 and len(rows) == 880640, "archive bounds")
    demand(len(info["batches"]) == 1 and info["remaining"] == [], "need continuation")
    batch = info["batches"][0]
    demand(batch["tables"] == list(LETTERS) and batch["seed"] == ORDER[0], "complete first challenge")
    demand(
        info
        == dict(
            schema="tfcd.negative-inputs.v1",
            protocol=PLAN,
            driver=CODE,
            parent=PARENT,
            har=digest(har),
            archive=digest(path),
            trace=hashlib.sha256(late + rows).hexdigest(),
            batches=[batch],
            remaining=[],
        ),
        "identity",
    )
    return (
        info,
        np.frombuffer(late, "u1").reshape(256, 2, 596),
        np.frombuffer(rows, "u1").reshape(20, 2, 256, 86),
    )


def check_neighbors(data):
    # A bit which was never read must not change the trace or the set of observed bits.
    demand(data.shape[-2] == 256, "rule axis")
    for k in range(8):
        neighbor = data[..., np.arange(256) ^ (1 << k), :]
        unused = (data[..., -1] & (1 << k)) == 0
        demand(np.array_equal(neighbor[unused], data[unused]), f"unseen bit {k}")


def delayed(rows):
    check_neighbors(rows.transpose(1, 0, 2))
    _, x, y = shifted()
    paths = np.unpackbits(rows[:, :, :-1], axis=-1, bitorder="little").reshape(-1, 7, 680)
    correct = paths[:, 0] == y[17]
    recall = paths[:, 2] == x[7, :, :2].argmax(1)
    first, drop = windows(correct, CUTS)
    cells = []
    for j, path in enumerate(paths):
        row = [
            (-1, 8)[j % 2],
            int(correct[j].sum()),
            int(path[1].sum()),
            int(path[3].sum()),
            int(recall[j].sum()),
            *first[j].tolist(),
            *drop[j].tolist(),
        ]
        cells.append(
            dict(
                row=row,
                miss=np.flatnonzero(~recall[j]).tolist(),
                seen=int(rows[j // 2, j % 2, -1]),
                digest=hashlib.sha256(rows[j // 2, j % 2, :-1].tobytes()).hexdigest(),
            )
        )
    return [cells[t : t + 2] for t in range(0, 512, 2)]


def now(rows, batch, har):
    check_neighbors(rows)
    x, y = train_data(har)[0][:2]
    answers = np.unpackbits(rows[:, :, :, :-1], axis=-1, bitorder="little")
    scores = np.zeros((256, 2), int)
    for i in range(20):
        _, truth, index = hard.draw_balanced(x, y, np.random.default_rng([batch["seed"] + i, 55]))
        demand(
            hashlib.sha256(np.asarray(index, dtype="<u4").tobytes()).hexdigest() == batch["orders"][i],
            "sample",
        )
        for w in range(2):
            if w:
                truth[160:300] ^= 1
                truth[420:560] ^= 1
            scores[:, w] += (answers[i, w, :, 60:] == truth[60:]).sum(1)
    return scores


def reasons(pair, normal, points, local):
    bad = []
    if pair[0]["row"][4] < normal:
        bad.append("baseline")
    if pair[1]["row"][4] < pair[0]["row"][4]:
        bad.append("retention")
    for name, item in zip(("normal", "fault"), pair, strict=True):
        if not all(0 < v <= 42 for v in item["row"][5:9]):
            bad.append(name + "_late")
        if any(item["row"][9:]):
            bad.append(name + "_relapse")
    for w, name in enumerate(WORLDS):
        if points[w] < local[w][0]:
            bad.append(name)
    return bad


def anchors(prior, late, scores, local):
    demand(digest(prior) == ANCHOR, "earlier policies")
    book = json.loads(prior.read_bytes())
    index = book["starts"].index(ORDER[0])
    proven = {}
    for k in range(8):
        tag = "m7" if k == 7 else f"n{k}"
        table = sum(1 << j for j in range(8) if k & j)
        proven[tag] = table
        demand(late[table][0]["row"] == book["late"][tag][-1]["normal"], "normal " + tag)
        demand([int(621 not in row["miss"]) for row in late[table]] == book["held621"][tag], "621 " + tag)
        for w, name in enumerate(WORLDS):
            row = book["now"][name][index]
            demand(
                row[:3] == local[w] and scores[table, w] == row[book["order"].index(tag)],
                "instant " + tag,
            )
    return proven


def summarize(records):
    panels = []
    for bit in (0, 1):
        group = [r for r in records if (r["rule"] >> 1) & 1 == bit]
        deltas = np.array([r["vs48"] for r in group])
        panels.append(
            dict(
                bit=bit,
                rules=len(group),
                delayed=sum(set(r["failed"]) <= set(WORLDS) for r in group),
                immediate=int((deltas >= 0).all(1).sum()),
                best=deltas.max(0).tolist(),
                worst=deltas.min(0).tolist(),
                floor=int(deltas.min(1).max()),
                joint=sum(not r["failed"] for r in group),
            )
        )
    return panels


def score(folder, har, prior=PRIOR):
    info, delays, answers = read_archive(folder, har)
    late = delayed(delays)
    batch = info["batches"][0]
    scores = now(answers, batch, har)
    local = batch["controls"]
    proven = anchors(prior, late, scores, local)
    records = []
    for t in LETTERS:
        bad = reasons(late[t], late[254][0]["row"][4], scores[t], local)
        records.append(
            dict(
                rule=t,
                late=late[t],
                now=scores[t].tolist(),
                vs48=(scores[t] - np.asarray(local)[:, 0]).tolist(),
                failed=bad,
                addresses=answers[:, :, t, -1].T.tolist(),
                digest=hashlib.sha256(answers[:, :, t, :-1].tobytes()).hexdigest(),
            )
        )
    demand(all(r["failed"] for r in records), "survivors require more trials")
    return dict(
        schema="tfcd.negative-table.v1",
        protocol=PLAN,
        prior=ANCHOR,
        tape=info,
        fields=FIELD,
        anchors=proven,
        summary=summarize(records),
        records=records,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder, args.har))
