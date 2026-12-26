"""Check request timing, per-address equivalence and every rejection independently."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from check_bank_count import nearest, samples
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_issued_outcome import possible, table
from check_live_proposal import comparators
from check_shifted_delay import LAYOUT, recover
from check_single_fault import base_mask

from tfcd.artifacts import digest, fixture

PLAN = ROOT / "research/NEGATIVE_TABLE_PROTOCOL.md"
EARLIER = ROOT / "research/evidence/write-reasons.json"
FIELDS = [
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


def consistent(blobs):
    # Every table in the subcube fixed by this path must yield the entire same tape.
    check(len(blobs) == 256, "all tables")
    for i, raw in enumerate(blobs):
        bits = raw[-1]
        alt = 255 - bits
        while alt:
            check(blobs[i ^ alt] == raw, f"path dependence {i} {alt}")
            alt = (alt - 1) & ~bits


def delay(blob, fault, base, peer):
    sent, asked, keep, taken, again, reply, success = table(blob[:-1])[0]
    normal = base[:, 1] > base[:, 0]
    cuts = LAYOUT[0]
    truth = normal ^ (np.searchsorted(cuts, np.arange(680), side="right") % 2 == 1)
    enabled = base_mask(1, 17, True)
    for j in range(680):
        check(enabled[j] == asked[j], "causal queries")
        arrived = j < 676 and j != fault and asked[j]
        if not arrived:
            check(not any((taken[j], again[j], reply[j], success[j])), "unanswered")
            continue
        ok = sent[j] == truth[j]
        check(reply[j] == ok, "original receipt")
        if not ok:
            enabled[j + 5 : j + 7] = True
        value = possible("matched", sent[j], ok, again[j])
        check(taken[j] == (value >= 0) and success[j] == (value == 1), "replayed receipt")
    times, fail = recover(sent[None, :], normal, cuts[None, :])
    first = times[0, :, 0].tolist()
    losses = []
    for j, k in enumerate(cuts):
        ok = sent[k : k + 62] == truth[k : k + 62]
        losses.append(
            next((n for n in range(21, 63) if 0 < first[j] < n and sum(ok[n - 20 : n].tolist()) < 19), 0)
        )
    check(np.array_equal(np.array(losses) > 0, fail[0, :, 0]), "relapse")
    miss = np.flatnonzero(keep != (peer[:, 1] > peer[:, 0])).tolist()
    record = [
        fault,
        int((sent == truth).sum()),
        int(asked.sum()),
        int(taken.sum()),
        680 - len(miss),
        *first,
        *losses,
    ]
    return dict(row=record, miss=miss, seen=blob[-1], digest=hashlib.sha256(blob[:-1]).hexdigest())


def panels(raw):
    pairs = [[raw[(2 * i + k) * 596 : (2 * i + k + 1) * 596] for k in (0, 1)] for i in range(256)]
    for view in zip(*pairs, strict=True):
        consistent(view)
    base, peer = fixture()[1][[17, 7]]
    out = []
    for clean, bad in pairs:
        x, y = table(clean[:-1])[0], table(bad[:-1])[0]
        check(x[1, 8] and np.array_equal(x[:2, :13], y[:2, :13]), "prefix")
        out.append([delay(clean, -1, base, peer), delay(bad, 8, base, peer)])
    return out


def instant(raw, har):
    scores = np.zeros((256, 2), int)
    control = np.zeros((2, 3), int)
    histories = [hashlib.sha256() for _ in range(256)]
    orders = []
    seen = [[[], []] for _ in range(256)]
    for i, (x, orig, hashed) in enumerate(samples(read(har)[0], 2027072101)):
        orders.append(hashed)
        for w in (0, 1):
            y = orig ^ (w * np.isin(np.arange(680), np.r_[160:300, 420:560])).astype(orig.dtype)
            h, knn = comparators(x, y)
            control[w] += [knn, int((nearest(x, y, 96) == y[60:]).sum()), int((h[60:] == y[60:]).sum())]
            offset = (2 * i + w) * 256
            group = [raw[j * 86 : (j + 1) * 86] for j in range(offset, offset + 256)]
            consistent(group)
            gold = sum(int(lab) << j for j, lab in enumerate(y))
            for t, blob in enumerate(group):
                seen[t][w].append(blob[-1])
                histories[t].update(blob[:-1])
                scores[t, w] += 620 - ((int.from_bytes(blob[:-1], "little") ^ gold) >> 60).bit_count()
    batch = dict(orders=orders, controls=control.tolist(), tables=list(range(256)), seed=2027072101)
    return batch, scores, seen, [v.hexdigest() for v in histories]


def fail(pair, target, margin):
    clean, broken = [a["row"] for a in pair]
    flags = {"baseline": clean[4] < target, "retention": broken[4] < clean[4]}
    for name, row in zip(("normal", "fault"), [clean, broken], strict=True):
        flags[name + "_late"] = min(row[5:9]) == 0 or max(row[5:9]) > 42
        flags[name + "_relapse"] = max(row[9:]) > 0
    flags.update(fixed=margin[0] < 0, reversing=margin[1] < 0)
    return [k for k in flags if flags[k]]


def verify(folder, har, report, prior=EARLIER):
    origin = json.loads(prior.read_bytes())
    archive = folder / "decisions.gz"
    with gzip.open(archive, "rb") as f:
        raw = f.read(512 * 596)
        rows = f.read(40 * 256 * 86)
        check(len(raw) == 512 * 596 and len(rows) == 40 * 256 * 86 and not f.read(1), "length")
    late = panels(raw)
    batch, scores, seen, traces = instant(rows, har)
    meta = dict(
        schema="tfcd.negative-inputs.v1",
        protocol=digest(PLAN),
        driver=digest(ROOT / "tools/negative_table.c"),
        parent=digest(ROOT / "research/evidence/switch-confirm.json"),
        har=digest(har),
        archive=digest(archive),
        trace=hashlib.sha256(raw + rows).hexdigest(),
        batches=[batch],
        remaining=[],
    )
    check(json.loads((folder / "inputs.json").read_bytes()) == meta, "metadata")
    scores = scores.tolist()
    idx = origin["starts"].index(batch["seed"])
    mapping = dict(n0=0, n1=170, n2=204, n3=238, n4=240, n5=250, n6=252, m7=254)
    for name, t in mapping.items():
        check(late[t][0]["row"] == origin["late"][name][80]["normal"], "normal retention")
        check([int(621 not in r["miss"]) for r in late[t]] == origin["held621"][name], "focus")
        for j, w in enumerate(["fixed", "reversing"]):
            prior_row = origin["now"][w][idx]
            check(
                scores[t][j] == prior_row[origin["order"].index(name)]
                and prior_row[:3] == batch["controls"][j],
                "matched control",
            )
    records = []
    for t in range(256):
        diff = [s - v[0] for s, v in zip(scores[t], batch["controls"], strict=True)]
        bad = fail(late[t], late[254][0]["row"][4], diff)
        check(bad, "incomplete exclusion")
        records.append(
            dict(
                rule=t,
                late=late[t],
                now=scores[t],
                vs48=diff,
                failed=bad,
                addresses=seen[t],
                digest=traces[t],
            )
        )
    summary = []
    for b in [0, 1]:
        group = [q for q in records if q["rule"] % 4 // 2 == b]
        deltas = [r["vs48"] for r in group]
        mins = list(map(min, deltas))
        hits = sum(not set(r["failed"]).difference(["fixed", "reversing"]) for r in group)
        summary.append(
            dict(
                bit=b,
                rules=128,
                delayed=hits,
                immediate=sum(n >= 0 for n in mins),
                best=list(map(max, zip(*deltas, strict=True))),
                worst=list(map(min, zip(*deltas, strict=True))),
                floor=max(mins),
                joint=0,
            )
        )
    expected = dict(
        schema="tfcd.negative-table.v1",
        protocol=digest(PLAN),
        prior=digest(prior),
        tape=meta,
        fields=FIELDS,
        anchors=mapping,
        summary=summary,
        records=records,
    )
    check(expected == json.loads(report.read_bytes()), "every result and reason")
    print("Verified 256 tables, 512 delayed histories, 10,240 instant histories and eight anchors.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("report", type=Path)
    opt = p.parse_args()
    verify(opt.folder, opt.har, opt.report)
