"""Use the UCI HAR volunteer split and total accelerometer only, no gyro or subject feature."""

import argparse
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from tfcd.activity import LABELS, ActivityLearner, features

SHA = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"


def load(z, part):
    def table(name):
        with z.open(f"UCI HAR Dataset/{part}/{name}_{part}.txt") as f:
            return np.loadtxt(f)

    return (
        np.stack([table("Inertial Signals/total_acc_" + a) for a in "xyz"], axis=2),
        table("y").astype(int) - 1,
        set(table("subject").astype(int).tolist()),
    )


def evaluate(source, output):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA:
        raise ValueError("source digest")
    with ZipFile(source) as outer, ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:
        x, y, train = load(z, "train")
        xt, yt, test = load(z, "test")
    if train & test:
        raise ValueError("subject leakage")
    learner = ActivityLearner()
    checkpoints = {}
    for i, (sample, label) in enumerate(zip(x, y, strict=True), 1):
        learner.teach(sample, int(label))
        if i in (500, 2000, len(y)):
            checkpoints[i] = learner.consolidate()
    elapsed = []
    pred = []
    for sample in xt:
        t = time.perf_counter_ns()
        k = features(sample) @ checkpoints[len(y)]
        pred.append(int(np.argmax(k)))
        elapsed.append(time.perf_counter_ns() - t)
    confusion = np.zeros((6, 6), int)
    np.add.at(confusion, (yt, pred), 1)
    weights = checkpoints[len(y)].astype("<f8").tobytes()
    with (output / "activity.bin").open("xb") as f:
        f.write(weights)
    excerpts = []
    start = []
    for k in range(6):
        t = int(np.flatnonzero(yt == k)[0])
        if not np.all(yt[t : t + 4] == k) or not np.array_equal(
            xt[t : t + 3, 64:], xt[t + 1 : t + 4, :64]
        ):
            raise ValueError("expected consecutive overlapping windows")
        start.append(t)
        excerpts.append(np.concatenate((xt[t], xt[t + 1 : t + 4, 64:].reshape(-1, 3))))
    quantized = np.rint(np.stack(excerpts) * 4096)
    if np.max(np.abs(quantized)) >= 32768:
        raise ValueError("excerpt scale")
    demo = quantized.astype("<i2").tobytes()
    with (output / "replay.bin").open("xb") as f:
        f.write(demo)
    report = dict(
        dataset="UCI HAR 240",
        source_sha256=SHA,
        sensors="3-axis total acceleration, g, 50 Hz",
        weights_sha256=hashlib.sha256(weights).hexdigest(),
        replay_sha256=hashlib.sha256(demo).hexdigest(),
        replay_start_indices_zero_based=start,
        weight_bytes=len(weights),
        sufficient_bytes=learner.gram.nbytes + learner.sums.nbytes,
        train_subjects=sorted(train),
        test_subjects=sorted(test),
        trained=len(y),
        queries=len(yt),
        correct=int(np.trace(confusion)),
        majority_train_class_correct=int(np.sum(yt == np.bincount(y).argmax())),
        labels=list(LABELS),
        actual_by_predicted=confusion.tolist(),
        software_window_ns=dict(
            zip(
                ("p50", "p99", "p999", "max"),
                np.quantile(elapsed, [0.5, 0.99, 0.999, 1.0], method="higher").tolist(),
                strict=True,
            )
        ),
    )
    with (output / "har.json").open("x") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zip", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    evaluate(args.zip, args.output)
