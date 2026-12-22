"""Replay the original recordings through tfcd-live, audit table work from encoded lessons."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import natural_eval as ne
import natural_source as ns
import numpy as np

from tfcd.artifacts import digest
from tfcd.field import DIM, encode
from tfcd.grounding import describe
from tfcd.journal import Record
from tfcd.pulse import CLIPS, PARTS, RATE, SIZE, Memory, excerpt
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "research/DELTA_PROTOCOL.md"
BODY_SIZE = PARTS * SIZE * 2
STEP_SIZE = BODY_SIZE + 3 * DIM * 4
TABLE_BYTES = 74992


def signature(reference):
    return hashlib.sha256(
        json.dumps(reference, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def keys(reference, source):
    examples = {(r["person"], i) for r in source["people"] for i, _ in r["donors"]}
    for series in reference["modes"].values():
        for row in series["rows"]:
            examples.update((row["person"], i) for _, i, _, _ in row["questions"])
    return sorted(examples)


def bundle(examples, records):
    pieces = bytearray()
    for p, i in examples:
        view = records[p - 1].example(i)
        short = np.stack([excerpt(block) for block in view.reshape(PARTS, RATE, 3, 3)])
        long = np.stack([encode(describe(view[:, j, :], native=True)) for j in range(3)])
        pieces.extend(short.astype("<i2").tobytes())
        pieces.extend(long.astype("<f4").tobytes())
    return ns.pack(pieces)


def lessons(doc, reference, source):
    examples = keys(reference, source)
    raw = ns.unpack(doc["encoded"], len(examples) * STEP_SIZE)
    out = {}
    for j, key in enumerate(examples):
        start = j * STEP_SIZE
        codes = np.frombuffer(raw, "<i2", PARTS * SIZE, start).reshape(PARTS, SIZE)
        long = np.frombuffer(raw, "<f4", 3 * DIM, start + BODY_SIZE).reshape(3, DIM).astype(np.float64)
        ensure(np.all(np.abs(codes.astype(np.int32)) <= 1280), "bad lesson codes")
        out[key] = (codes, long)
    return out


def pairs(lengths):
    return (sum(lengths) ** 2 - sum(x * x for x in lengths)) // 2


def affected(groups, word):
    """Count invalidations independently. Rebuild all old distances whenever eviction is possible."""
    dirty = Counter({word: PARTS})
    if word not in groups or len(groups[word]) < CLIPS:
        return dirty
    spans = [len(c) for c in groups.values()]
    offset = sum(spans[: list(groups).index(word)])
    owners = np.repeat(np.arange(len(spans)), spans)
    if len(spans) > 1:
        bank = np.vstack(tuple(groups.values())).astype(np.int32)
        diag = (bank * bank).sum(axis=1, dtype=np.int32)
        distances = diag[:, None] + diag[None, :] - 2 * (bank @ bank.T)
        distances[owners[:, None] == owners[None, :]] = np.iinfo(np.int32).max
        witness = distances.argmin(1)
        invalid = owners[(witness >= offset) & (witness < offset + PARTS)]
        for key, n in zip(groups, np.bincount(invalid, minlength=len(spans)).tolist(), strict=True):
            dirty[key] += n
    return dirty


def update(m, prior, word, features):
    codes, long = features
    m.book.teach(word, long)
    m.clips[word] = np.vstack([m.clips[word], codes])[-CLIPS:] if word in m.clips else codes
    n = m.book.lessons
    return Record(n, 0, n, bytes.fromhex(prior.digest), m.pack())


def size_after(m, dirty):
    n = m.lengths()
    full = pairs(n)
    retained = [len(g) - dirty[k] for k, g in m.clips.items()]
    ensure(min(retained) >= 0, "too many dirty vectors")
    clean = pairs(retained)
    return [sum(n), full - clean, full, sum(n) - sum(retained), TABLE_BYTES]


def seed_memory(source, p, mode, examples):
    m = Memory()
    receipt = Record(0, 0, 0, bytes(32), b"")
    if mode.startswith("transfer"):
        for source_p, i, k in ne.donors(source["people"], p):
            ensure(p != source_p, "same person in pretraining")
            receipt = update(m, receipt, ns.NAMES[k], examples[source_p, i])
    return m, receipt


def audit_person(row, mode, source, examples, builds):
    p = row["person"]
    m, state = seed_memory(source, p, mode, examples)
    ensure(state.digest == row["initial"], "wrong initial journal")
    expected = []
    initial = evictions = lost = 0
    if m.clips:
        dirty = {w: len(c) for w, c in m.clips.items()}
        expected.append(size_after(m, dirty))
        initial = expected[0][1]
    for _, i, k, checksum in row["questions"]:
        word = ns.NAMES[k]
        evictions += int(word in m.clips and len(m.clips[word]) == CLIPS)
        dirty = affected(m.clips, word)
        lost += sum(dirty.values()) - PARTS
        state = update(m, state, word, examples[p, i])
        ensure(state.digest == checksum, "different lesson chain")
        expected.append(size_after(m, dirty))
    ensure(state.digest == row["final"] and builds == expected, "different incremental table cost")
    return dict(
        tables=len(builds),
        initial=initial,
        evictions=evictions,
        lost_witnesses=lost,
        updated=sum(s[3] for s in builds),
        vectors=sum(s[0] for s in builds),
        incremental=sum(s[1] for s in builds),
        full=sum(s[2] for s in builds),
    )


def recompute(doc, source, reference):
    ensure(
        doc["schema"] == "tfcd.delta.v1"
        and doc["dataset"] == ns.SHA
        and doc["reference"] == signature(reference)
        and doc["protocol"] == digest(PROTOCOL)
        and set(doc["builds"]) == set(ne.MODES)
        and not doc["physical_authority"]
        and not doc["real_time"],
        "changed comparison",
    )
    clips = lessons(doc, reference, source)
    out = {}
    for mode in ne.MODES:
        counts = Counter()
        ref = reference["modes"][mode]
        detail = []
        for row, builds in zip(ref["rows"], doc["builds"][mode], strict=True):
            item = audit_person(row, mode, source, clips, builds)
            counts.update(item)
            detail.append(item)
        totals = ref["summary"]["totals"]
        ensure(
            counts["full"] == totals["setup"] and counts["incremental"] <= counts["full"],
            "baseline changed",
        )
        out[mode] = dict(
            people=detail, totals=dict(counts, queries=totals["comparisons"], seconds=totals["seconds"])
        )
    return out


def audit(doc, source, reference):
    ensure(recompute(doc, source, reference) == doc["summary"], "wrong delta comparison")


def trial(records, source, reference, folder):
    builds = {mode: [] for mode in ne.MODES}
    actual = ne.trial(records, source, folder, updates=builds)
    ensure(actual == reference, "a per-second output or a lesson changed")
    doc = dict(
        schema="tfcd.delta.v1",
        dataset=ns.SHA,
        protocol=digest(PROTOCOL),
        reference=signature(actual),
        builds=builds,
        encoded=bundle(keys(actual, source), records),
        physical_authority=False,
        real_time=False,
    )
    doc["summary"] = recompute(doc, source, actual)
    for mode, q in doc["summary"].items():
        print(mode, q["totals"], flush=True)
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--quality", required=True, type=Path)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--archive", required=True, type=Path)
    args = p.parse_args()
    ensure(digest(args.data) == ns.SHA, "different PAMAP2 archive")
    quality = json.loads(args.quality.read_bytes())
    ref = json.loads(args.reference.read_bytes())
    ne.audit(ref, quality)
    records = list(ns.read(args.data))
    ensure(ns.describe(records) == quality, "changed recordings")
    document = trial(records, quality, ref, args.archive)
    with (args.archive / "delta.json").open("x", encoding="utf-8") as f:
        print(json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
