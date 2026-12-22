"""Use equal observed endpoints to compare fixed-count and integrated wrist windows."""

import argparse
import base64
import io
import json
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

import dormant_eval as fit
import lineage_eval
import numpy as np
import wrist_data

from tfcd.activity import features
from tfcd.artifacts import digest
from tfcd.dormant import Circuit
from tfcd.lineage import Batch
from tfcd.time_grid import BIN_NS, GAP_NS, ClockGrid
from tfcd.trace import ensure

PROTOCOL = fit.PROTOCOL.parent / "WRIST_CLOCK_PROTOCOL.md"
PROFILE = "watch-time"


def reference(points, stamps):
    # Compare integrated area at absolute window edges to an independent prefix integral.
    t = stamps - stamps[0]
    edges = np.arange(129, dtype=np.int64) * BIN_NS
    left = np.minimum(np.searchsorted(t, edges, side="right") - 1, len(t) - 2)
    dc = np.diff(t)
    rate = np.diff(points, axis=0) / dc[:, None]
    full = np.vstack((np.zeros(3), np.cumsum(dc[:, None] * (points[1:] + points[:-1]) / 2, axis=0)))
    dt = (edges - t[left])[:, None]
    total = full[left] + dt * (points[left] + rate[left] * dt / 2)
    return np.diff(total, axis=0) / BIN_NS


def subject(raw, p):
    x = np.loadtxt(io.BytesIO(raw.replace(b";", b"")), dtype=wrist_data.TYPE, delimiter=",", ndmin=1)
    ensure((x["person"] == p).all(), "mixed person")
    points = x["axis"] / 9.80665
    stamps = x["time"]
    changes = x["code"][1:] != x["code"][:-1]
    dt = np.diff(stamps)
    differences = dt[~changes]
    ensure(np.min(differences) > 0, "broken time")
    observed = []
    recent = []
    labels = []
    matched = []
    checked = discarded = 0
    difference = 0.0
    max_latency = 0
    indices = np.r_[0, np.flatnonzero(changes | (dt > GAP_NS)) + 1, len(x)]
    for a, b in pairwise(indices):
        label = wrist_data.CODES.index(x["code"][a].decode("ascii"))
        grid = ClockGrid()
        tested = False
        for i in range(a, b):
            item = grid.push(points[i], int(stamps[i]))
            if item is None:
                continue
            ensure(
                item.available_ns == stamps[i] and item.stop_ns <= stamps[i] and item.stream == 0,
                "off-by-one sensor reading",
            )
            max_latency = max(max_latency, item.available_ns - item.stop_ns)
            if not tested:
                other = reference(points[a : i + 1], stamps[a : i + 1])
                difference = max(difference, float(np.max(abs(item.frame - other))))
                checked += 1
                tested = True
            matched.append(i - a + 1 >= 128)
            if matched[-1]:
                recent.append(features(points[i - 127 : i + 1]))
            observed.append(features(item.frame))
            labels.append(label)
        discarded += grid.n
    ensure(difference <= 1e-9, "integration mismatch")
    return (
        np.stack(observed),
        np.stack(recent),
        np.array(matched),
        np.array(labels),
        dict(
            person=p,
            median=int(np.median(differences)),
            samples=len(points),
            windows=len(observed),
            paired=len(recent),
            tail_bins=discarded,
            checked=checked,
            max_error=difference,
            gap=int((differences > GAP_NS).sum()),
            max_lag=max_latency,
            support=np.bincount(labels, minlength=18).tolist(),
        ),
    )


def data(path):
    ensure(digest(path) == wrist_data.SHA, "different wrist source")
    splits = []
    quality = []
    with ZipFile(path) as outer, ZipFile(io.BytesIO(outer.read("wisdm-dataset.zip"))) as z:
        for fold, subjects in enumerate(wrist_data.RANGES):
            chunks = []
            for p in subjects:
                raw = z.read(f"wisdm-dataset/raw/watch/accel/data_{p}_accel_watch.txt")
                x, before, matched, labels, info = subject(raw, p)
                chunks.append((x, before, matched, labels, np.full(len(x), p)))
                quality.append(info)
            print("integrated", fold, len(quality), flush=True)
            combined = [np.concatenate(values) for values in zip(*chunks, strict=True)]
            splits.append(combined)
    return splits, quality


def cohort_data(chunks):
    result = []
    for (x, _, _, y, who), ids, split in zip(
        chunks[:2], wrist_data.RANGES[:2], lineage_eval.CUT["watch"], strict=True
    ):
        batches = []
        for subjects in np.split(list(ids), split):
            mask = np.isin(who, subjects)
            batches.append(Batch(x[mask], y[mask], who[mask]))
        result.append(batches)
    return list(zip(*result, strict=True))


def compare(doc):
    prior = doc["prior"]
    trained = doc["trained"]
    size = trained["size"][2]
    y = fit.read_codes(trained["labels"], size, 18)
    who = np.repeat(np.arange(1640, 1651), [v["windows"] for v in doc["people"][-11:]])
    mask = fit.read_codes(prior["paired"], size, 2).astype(bool)
    old = fit.read_codes(prior["raw"], int(mask.sum()), 18) == y[mask]
    smoothed = fit.read_codes(prior["timed"], size, 18) == y
    final = fit.read_codes(trained["arms"]["residual"]["loaded"]["predictions"], size, 18) == y
    by = []
    for p in wrist_data.RANGES[-1]:
        selected = who[mask] == p
        raw, grid = old[selected], smoothed[mask][selected]
        detail = [
            int((raw & grid).sum()),
            int((raw & ~grid).sum()),
            int((~raw & grid).sum()),
            int((~raw & ~grid).sum()),
        ]
        full = who == p
        by.append(
            dict(
                person=p,
                table=detail,
                n=int(full.sum()),
                prior=int(smoothed[full].sum()),
                after=int(final[full].sum()),
            )
        )
    return by


def evaluate(parts, quality, previous, root):
    prior = previous["profiles"]["watch"]
    selected = prior["arms"]["residual"]["slots"]
    entry = next(
        z for z in [prior["base"], *prior["arms"]["residual"]["trials"]] if z["active"] == selected
    )
    old = Circuit.restore(base64.b64decode(entry["program"], validate=True), "watch")
    split = [(a[0], a[3], list(ids)) for a, ids in zip(parts, wrist_data.RANGES, strict=True)]
    (root / "single").mkdir()
    trained = fit.survey(PROFILE, split, root / "single")
    (root / "updates").mkdir()
    evolving = lineage_eval.survey(cohort_data(parts), split[-1], PROFILE, root / "updates")
    x, plain, mask, _, _ = parts[-1]
    unchanged = dict(
        hash=entry["sha256"],
        paired=fit.codes(mask),
        raw=fit.codes(old.scores(plain).argmax(1)),
        timed=fit.codes(old.scores(x).argmax(1)),
    )
    doc = dict(
        schema="tfcd.wrist.clock.v1",
        protocol=digest(PROTOCOL),
        source=wrist_data.SHA,
        people=quality,
        prior=unchanged,
        trained=trained,
        lineage=evolving,
    )
    doc["evaluation"] = compare(doc)
    return doc


def audit(doc, previous, root=None):
    ensure(
        doc["schema"] == "tfcd.wrist.clock.v1"
        and doc["protocol"] == digest(PROTOCOL)
        and doc["source"] == wrist_data.SHA,
        "different grid",
    )
    trained = doc["trained"]
    fit.audit_profile(PROFILE, trained, root / "single" if root else None)
    lineage_eval.verify(PROFILE, doc["lineage"], trained, root / "updates" if root else None)
    expect = previous["profiles"]["watch"]
    original = expect["arms"]["residual"]
    model = next(z for z in [expect["base"], *original["trials"]] if z["active"] == original["slots"])
    ensure(
        trained["subjects"] == expect["subjects"] and doc["prior"]["hash"] == model["sha256"],
        "different baseline",
    )
    for a, b in zip(doc["people"], previous["watch_sources"], strict=True):
        ensure(
            a["person"] == b["person"]
            and a["samples"] == b["samples"]
            and a["gap"] == b["over_100000000"]
            and a["median"] > 0
            and 0 <= a["max_lag"] < GAP_NS
            and 0 <= a["max_error"] <= 1e-9
            and a["checked"] > 0
            and 0 < a["paired"] <= a["windows"] == sum(a["support"])
            and len(a["support"]) == 18,
            "changed participant",
        )
    for i, ids in enumerate(wrist_data.RANGES):
        groups = np.sum([d["support"] for d in doc["people"] if d["person"] in ids], axis=0)
        ensure(int(groups.sum()) == trained["size"][i], "dataset rows")
        if i == 1:
            ensure(groups.tolist() == trained["population"], "invalid validation counts")
        if i == 2:
            ensure(
                groups.tolist() == np.sum(trained["base"]["confusion"], axis=1).tolist(),
                "changed evaluation subjects",
            )
    ensure(compare(doc) == doc["evaluation"], "different pair outcomes")
    for case, quality in zip(doc["evaluation"], doc["people"][-11:], strict=True):
        ensure(sum(case["table"]) == quality["paired"], "missed pairs")


def save(doc, prior, root):
    audit(doc, prior, root)
    with (root / "wrist-clock.json").open("x") as f:
        print(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
    print(np.sum([r["table"] for r in doc["evaluation"]], axis=0), doc["trained"]["size"])
    print({a: b["loaded"]["hits"] for a, b in doc["trained"]["arms"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prior", type=Path, default=PROTOCOL.parent / "evidence/dormant.json")
    args = p.parse_args()
    prior = json.loads(args.prior.read_bytes())
    fit.audit(prior)
    args.output.mkdir(mode=0o700)
    fresh = evaluate(*data(args.source), prior, args.output)
    save(fresh, prior, args.output)
