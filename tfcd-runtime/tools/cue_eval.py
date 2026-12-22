"""Compare real accelerometer cue recall. Fixed query set in research/CUE_PROTOCOL.md."""

import argparse
import hashlib
import io
import json
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

import har_eval
import numpy as np

from tfcd.activity import ActivityLearner, features
from tfcd.artifacts import digest
from tfcd.consolidation import Archive
from tfcd.episodes import Centroids
from tfcd.journal import initialize, journal
from tfcd.trace import ensure


def transition(x, i):
    if i not in range(0, 64, 4) or x.shape != (128, 3):
        raise ValueError("bad segment")
    # One observed step is held beyond the encoded past. Duplicating the samples
    # supplies a common FFT length for this new task, not an increased sample rate.
    return np.repeat(x[i : i + 64], 2, axis=0), x[i + 64]


def run(path):
    ensure(digest(path) == har_eval.SHA, "source changed")
    with ZipFile(path) as outer, ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:
        train, y, people = har_eval.load(z, "train")
        test, v, held = har_eval.load(z, "test")
    ensure(not people & held, "people overlap")
    rng = np.random.default_rng(5022880)
    index = rng.permutation(len(test))[:2880]
    starts = rng.integers(0, 16, size=len(index)) * 4
    frozen = np.column_stack((index, starts)).astype("<u2")
    baseline = Centroids(6, 80)
    archive = Archive(6, 80)
    recent = np.empty((24, 80))
    keys = np.empty(24, dtype=int)
    regression = ActivityLearner()
    data = hashlib.sha256()
    query = hashlib.sha256(frozen.tobytes())
    count = 0
    watermarks = set()
    io_ns = []
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "archive"
        initialize(path)
        with journal(path) as store:
            for sample, tag in zip(train, y, strict=True):
                for offset in range(0, 64, 4):
                    hist, next_sensor = transition(sample, offset)
                    cue = features(hist)
                    # Mark the complete observation including its outcome. This is
                    # an activity retrieval task, not an individual raw data archive.
                    data.update(hist[::2].astype("<f8").tobytes())
                    data.update(next_sensor.astype("<f8").tobytes())
                    data.update(bytes([int(tag)]))
                    baseline.add(int(tag), cue)
                    archive.insert(int(tag), cue)
                    recent[count % 24] = cue / np.linalg.norm(cue)
                    keys[count % 24] = tag
                    regression.gram += np.outer(cue, cue)
                    regression.sums[:, tag] += cue
                    regression.seen += 1
                    count += 1
                    if count % 4096 == 0 or count == len(y) * 16:
                        t = time.perf_counter_ns()
                        record = store.publish(count, archive.pack())
                        io_ns.append(time.perf_counter_ns() - t)
                        archive = Archive.unpack(record.data)
                        watermarks.add(
                            (archive.nbytes, len(record.data), (path / "state").stat().st_size)
                        )
        with journal(path) as reader:
            ensure(
                reader.current.tick == count and int(archive.data["count"].sum()) == count,
                "count mismatch",
            )
            archive = Archive.unpack(reader.current.data)
            record = reader.current
    ensure(len(watermarks) == 1, "storage growth")
    weights = regression.consolidate()
    base = compressed = small = linear = changes = 0
    timings = []
    for j, start in frozen:
        hist, target = transition(test[j], int(start))
        a = features(hist)
        query.update(hist[::2].astype("<f8").tobytes())
        query.update(target.astype("<f8").tobytes())
        query.update(bytes([int(v[j])]))
        gold = baseline.choose(a)
        t = time.perf_counter_ns()
        cold = archive.choose(a)
        timings.append(time.perf_counter_ns() - t)
        base += int(gold == v[j])
        compressed += int(cold == v[j])
        changes += int(gold != cold)
        small += int(keys[(recent @ a).argmax()] == v[j])
        linear += int((a @ weights).argmax() == v[j])
    return dict(
        schema="tfcd.cues.v1",
        protocol="research/CUE_PROTOCOL.md",
        source_sha256=har_eval.SHA,
        training_sha256=data.hexdigest(),
        query_sha256=query.hexdigest(),
        query_indices=frozen.tolist(),
        complete_events=count,
        queries=len(index),
        training_bytes=count * (65 * 3 * 8 + 1),
        centroids=base,
        archive=compressed,
        changed=changes,
        recent=small,
        linear=linear,
        recent_classes=len(set(keys)),
        centroid_bytes=baseline.nbytes,
        storage_array_payload_file=list(next(iter(watermarks))),
        commits=record.generation,
        archive_sha256=record.digest,
        largest_commit_ns=max(io_ns),
        p999_recall_ns=int(np.quantile(timings, 0.999, method="higher")),
        concurrent_rt=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("uci", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    r = run(a.uci)
    with a.output.open("x") as f:
        json.dump(r, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    print({k: v for k, v in r.items() if k != "query_indices"})
