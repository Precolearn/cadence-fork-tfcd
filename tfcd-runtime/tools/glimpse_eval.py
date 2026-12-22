"""Full decisions, exact stopping prefixes and repeated learning across all public timelines."""

import argparse
import hashlib
import json
import lzma
from pathlib import Path

import motion_source
import numpy as np
import scout_eval as study

from tfcd.artifacts import HOME, digest, write
from tfcd.glimpse import CODES, RESULT, VOTES, Glimpse
from tfcd.grove import CHUNK, VOTERS
from tfcd.motion_data import foundation
from tfcd.movement import WIDTH, describe, describe_many
from tfcd.scout import Reader, choose
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
MODES = ("dense", "paths", "early", "squared", "range")
GROUPS = ("frozen", "adaptive")
FIELDS = ("trees", "splits", "roots", "measured", "features", "early")


def hashes():
    paths = [
        "tools/glimpse_eval.py",
        "src/tfcd/glimpse.py",
        "native/glimpse.c",
        "native/tfcd_glimpse.h",
        "native/glimpse_audit.c",
        "research/GLIMPSE_PROTOCOL.md",
    ]
    return study.files() | {k: digest(ROOT / k) for k in paths}


def read(path):
    return json.loads(path.read_bytes())


def ballots(forest, obs):
    seen = [0] * (CODES - VOTES)
    count = 0
    stop = None
    for i, tree in enumerate(forest.trees, start=1):
        label, path = tree.walk(obs.code)
        count += len(path)
        seen[label] += 1
        first, second = sorted(seen, reverse=True)[:2]
        if stop is None and (first > second + VOTERS - i or i == VOTERS):
            stop = (i, count, seen.copy())
    ensure(seen[: len(forest.words)] == list(obs.outcome.votes), "ballot mismatch")
    return (VOTERS, count, seen), stop


def verify(reader, batch, arrays):
    for i, item in enumerate(batch):
        all_votes, prefix = ballots(reader.forest, item)
        winner = reader.forest.words.index(item.outcome.label) if item.outcome.label else -1
        for mode, values in enumerate(arrays):
            actual = values[i].tolist()
            key, n, path, roots, measured, present = actual[:VOTES]
            ensure(
                key == winner
                and (n, path, actual[VOTES:CODES]) == (all_votes if mode < 2 else prefix)
                and 0 <= roots <= 120
                and 0 <= measured < 1 << WIDTH
                and 0 <= present < 1 << WIDTH
                and not present & ~measured
                and (mode or present == (1 << WIDTH) - 1),
                "wrong voting prefix or statistic",
            )
            ensure(
                actual[CODES:] == [v if present >> j & 1 else 0 for j, v in enumerate(item.code)],
                "measurement mismatch",
            )


def totals(arrays):
    return {
        name: dict(
            zip(
                FIELDS,
                (
                    int(a[:, 1].sum()),
                    int(a[:, 2].sum()),
                    int(a[:, 3].sum()),
                    sum(int(t).bit_count() for t in a[:, 4]),
                    sum(int(t).bit_count() for t in a[:, 5]),
                    int((a[:, 1] < VOTERS).sum()),
                ),
                strict=True,
            )
        )
        for name, a in zip(MODES, arrays, strict=True)
    }


def examine(source, prior, folder, create):
    teacher = foundation()
    readers = [Reader.build(teacher), Reader.build(teacher)]
    kernels = [Glimpse(r) for r in readers]
    people = []
    root_inputs = hashlib.sha256()
    identities = [hashlib.sha256(), hashlib.sha256()]
    for (tag, x, codes, y, expected_data), ref, expected in zip(
        source, prior["tags"], prior["online"]["active"]["people"], strict=True
    ):
        name = tag["person"]
        n = len(x)
        ensure(
            tag == ref and n == tag["seconds"] and len(y) == n and x.shape == (n, 25, 3, 3),
            "different raw study",
        )
        raw = [describe(row) for row in x]
        ensure(
            np.array_equal(codes, raw)
            and motion_source.provenance(x) == tag["raw"]
            and motion_source.provenance(y) == tag["labels"],
            "different features or labels",
        )
        root_inputs.update(x.astype("<i2", copy=False).tobytes())
        group = {}
        rows = []
        for index, label in enumerate(GROUPS):
            live = bool(index)
            reader = readers[index]
            start = study.vote_digest(reader)
            calls = []
            predicted = []
            all_data = (
                np.empty((len(MODES), n, RESULT), dtype=np.int32) if create else expected_data[index]
            )
            for pos in range(0, n, CHUNK):
                samples = x[pos : pos + CHUNK]
                batch = tuple(
                    reader.observe(row, i * 10**9) for i, row in enumerate(raw[pos : pos + CHUNK])
                )
                arrays = all_data[:, pos : pos + CHUNK]
                active = kernels[index]
                for mode, a in enumerate(arrays):
                    if create:
                        a[:] = active.detail(samples, mode)
                    else:
                        ensure(np.array_equal(a, active.detail(samples, mode)), "native trace differs")
                    ensure(np.array_equal(active.labels(samples, mode), a[:, 0]), "different thin output")
                verify(reader, batch, arrays)
                predicted.extend(item.outcome.label for item in batch)
                if live and len(batch) == CHUNK:
                    chosen = choose(batch, reader.lessons).slot
                    t = pos + chosen
                    k = int(y[t])
                    calls.append([t, k])
                    if k > 0:
                        reader = reader.learned(batch[chosen], study.NAMES[k])
                        kernels[index] = Glimpse(reader)
            readers[index] = reader
            identities[index].update(bytes(study.NAMES.index(p) if p else 0 for p in predicted))
            title = study.vote_digest(reader)
            score = study.count(y.tolist(), predicted)
            if live:
                ensure(
                    title == expected["revision"]
                    and score == expected["live"]
                    and len(calls) == expected["questions"],
                    "online disagreement",
                )
            else:
                ensure(
                    score == prior["fixed_people"][len(people)]["relative"] and not calls,
                    "frozen disagreement",
                )
            group[label] = dict(
                from_tree=start,
                to_tree=title,
                stats=totals(all_data),
                score=score,
                questions=len(calls),
                updates=sum(k > 0 for _, k in calls),
                schedule=study.code(calls),
            )
            rows.append(all_data)
        path = folder / f"trace-{name}.xz"
        if create:
            with lzma.open(path, "xb", preset=0) as f:
                f.write(x.astype("<i2", copy=False).tobytes())
                f.write(y.astype("i1", copy=False).tobytes())
                for block in rows:
                    f.write(block.astype("<i4", copy=False).tobytes())
        people.append(dict(person=name, n=n, parts=group, digest=digest(path)))
    reduced = {
        label: {
            mode: {k: sum(r["parts"][label]["stats"][mode][k] for r in people) for k in FIELDS}
            for mode in MODES
        }
        for label in GROUPS
    }
    return dict(
        schema="tfcd.glimpse.compare.v1",
        raw=root_inputs.hexdigest(),
        outcomes={k: v.hexdigest() for k, v in zip(GROUPS, identities, strict=True)},
        total=sum(p["n"] for p in people),
        people=people,
        stats=reduced,
    )


def archive(folder, prior):
    for meta in prior["tags"]:
        n = meta["seconds"]
        with lzma.open(folder / f"trace-{meta['person']}.xz") as f:
            x = np.frombuffer(f.read(n * 450), dtype="<i2").reshape(n, 25, 3, 3)
            y = np.frombuffer(f.read(n), dtype="i1").astype(np.int16)
            data = np.frombuffer(f.read(), dtype="<i4").reshape(2, len(MODES), n, RESULT)
        yield meta, x, describe_many(x), y, data


def audit(report, prior, folder=None, replay=False):
    result = report["comparison"]
    n = result["total"]
    ensure(
        report["files"] == hashes()
        and n == sum(t["seconds"] for t in prior["tags"])
        and len(report["binary"]) == 64,
        "glimpse trial sources",
    )
    ensure([r["person"] for r in result["people"]] == list(motion_source.HOLD), "incorrect device cohort")
    for name in GROUPS:
        dense = result["stats"][name]["dense"]
        ensure(
            dense["trees"] == 9 * n and dense["features"] == WIDTH * n and dense["early"] == 0,
            "dense workload",
        )
        ensure(
            result["stats"][name]["paths"]["trees"] == 9 * n
            and not result["stats"][name]["paths"]["early"],
            "partial votes",
        )
        for mode in MODES:
            t = result["stats"][name][mode]
            for k in FIELDS:
                ensure(
                    t[k] == sum(row["parts"][name]["stats"][mode][k] for row in result["people"]),
                    "different workload count",
                )
            if mode in MODES[2:]:
                ensure(
                    all(t[k] == result["stats"][name]["early"][k] for k in ("trees", "splits", "early")),
                    "different shortcut",
                )
        if name == "adaptive":
            ensure(
                [p["parts"][name]["to_tree"] for p in result["people"]]
                == [r["revision"] for r in prior["online"]["active"]["people"]],
                "tree disagreement",
            )
    if folder:
        ensure(report == read(folder / "report.json"), "unexpected report")
        for p in result["people"]:
            ensure(p["digest"] == digest(folder / f"trace-{p['person']}.xz"), "different trace")
        if replay:
            ensure(result == examine(archive(folder, prior), prior, folder, False), "replay mismatch")


def evaluate(zip_path, folder, prior):
    folder.mkdir(mode=0o700)
    files = hashes()
    source = ((*row, None) for row in motion_source.study(zip_path, motion_source.HOLD))
    result = examine(source, prior, folder, True)
    doc = dict(comparison=result, files=files, binary=digest(HOME / "libtfcd_glimpse.so"))
    write(folder / "report.json", doc)
    audit(doc, prior, folder)
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mhealth", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--prior", type=Path, default=ROOT / "research/evidence/scout-1.json")
    a = parser.parse_args()
    r = evaluate(a.mhealth, a.folder, read(a.prior))["comparison"]
    print(r["total"], r["outcomes"])
    for k in GROUPS:
        for mode in MODES:
            print(k, mode, r["stats"][k][mode])
