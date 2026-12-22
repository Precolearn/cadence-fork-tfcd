"""Cross-placement and bounded-reuse study. See research/SENSOR_PROTOCOL.md before running."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from tfcd.activity import PROFILES, ActivityLearner, WindowReader, features, read_weights

SHA = "0bf7446dd2e6aca6f7a6ea55012c7e3d7a43887c34c6d05d480473f3216ee07b"
CODES = ["wlk", "ups", "dws", "sit", "std", "jog"]


def files(z):
    rows = {}
    for name in z.namelist():
        match = re.fullmatch(r"B_Accelerometer_data/([a-z]{3})_(\d+)/sub_(\d+)\.csv", name)
        if not match:
            continue
        k = CODES.index(match[1])
        i, tr = int(match[3]), int(match[2])
        if (i, k, tr) in rows or not 1 <= i <= 24:
            raise ValueError("duplicate file")
        rows[i, k, tr] = name
    if len(rows) != 360:
        raise ValueError("incomplete archive")
    return dict(sorted(rows.items()))


def accel(z, path):
    with z.open(path) as f:
        x = np.loadtxt(f, skiprows=1, delimiter=",", usecols=(1, 2, 3))
    if x.ndim != 2 or len(x) < 384 or not np.all(np.abs(x) <= 16):
        raise ValueError("bad acceleration")
    return x


def windows(x, hop=64):
    for i in range(0, len(x) - 127, hop):
        yield x[i : i + 128]


def teach(z, rows):
    train = ActivityLearner()
    few = ActivityLearner()
    seen = set()
    for (i, k, _), name in rows.items():
        if i > 12:
            continue
        data = accel(z, name)
        for x in windows(data):
            train.teach(x, k)
        if (i, k) not in seen:
            for x in windows(data[:384], hop=128):
                few.teach(x, k)
            seen.add((i, k))
    if few.seen != 216:
        raise ValueError("support set")
    return train, few


def summary(cm):
    return dict(
        correct=int(cm.trace()),
        total=int(cm.sum()),
        actual_by_predicted=cm.tolist(),
        macro_recall=float(np.mean(cm.diagonal() / cm.sum(axis=1))),
    )


def score(z, rows, people, weights, few, majority):
    waist = read_weights()
    labels = ("constant", "few", "pocket", "adaptive")
    all_cm = {key: np.zeros((6, 6), int) for key in labels}
    common = np.zeros((3, 2), int)
    per_subject = []
    reused = mismatch = seams = unsafe = 0
    stitched = WindowReader(weights, True)
    for i in people:
        person = np.zeros((6, 6), int)
        for (who, k, _), name in rows.items():
            if i != who:
                continue
            adaptive = WindowReader(weights, True)
            data = accel(z, name)
            for idx, x in enumerate(windows(data)):
                f = features(x)
                a, b, c = (int(np.argmax(f @ w)) for w in (waist, few, weights))
                if k < 5:
                    for j, p in enumerate((a, b, c)):
                        common[j] += int(p == k), 1
                d = adaptive.classify(x)
                for tag, pred in zip(labels, (majority, b, c, d), strict=True):
                    all_cm[tag][k, pred] += 1
                person[k, c] += 1
                reused += int(adaptive.age > 0)
                mismatch += int(c != d)
                # Separate artificial boundary stress. Concatenate windows in file order,
                # deliberately withholding the gap reset. Never used for primary accuracy.
                pred = stitched.classify(x)
                if idx == 0:
                    seams += 1
                    unsafe += int(pred != c)
        per_subject.append(dict(person=i, windows=int(person.sum()), correct=int(person.trace())))
    return dict(
        people=per_subject,
        **{tag: summary(cm) for tag, cm in all_cm.items()},
        full_feature_calls_skipped=reused,
        changed_prediction=mismatch,
        artificial_file_starts=seams,
        artificial_first_prediction_differs=unsafe,
        common_five={
            key: dict(correct=int(n), total=int(t))
            for key, (n, t) in zip(("waist", "few", "pocket"), common, strict=True)
        },
    )


def evaluate(source, out):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA:
        raise ValueError("wrong zip digest")
    with ZipFile(source) as z:
        rows = files(z)
        all_train, few = teach(z, rows)
        weights = all_train.consolidate()
        few_w = few.consolidate()
        majority = int(np.argmax(all_train.sums[0]))
        packed = weights.astype("<f8").tobytes()
        report = dict(
            dataset="MotionSense B_Accelerometer_data",
            source_sha256=SHA,
            train_subjects=list(range(1, 13)),
            labels=list(PROFILES["pocket"]),
            trained_windows=all_train.seen,
            few_shot_windows=few.seen,
            majority=majority,
            weights_sha256=hashlib.sha256(packed).hexdigest(),
            diagnostic=score(z, rows, range(13, 17), weights, few_w, majority),
            test=score(z, rows, range(17, 25), weights, few_w, majority),
        )
        with (out / "pocket.bin").open("xb") as f:
            f.write(packed)
        with (out / "pocket.json").open("x") as f:
            json.dump(report, f, ensure_ascii=False, sort_keys=True, indent=2)
            f.write("\n")
    print(report["weights_sha256"], report["trained_windows"])
    for group in ("diagnostic", "test"):
        r = report[group]
        print(group, r["common_five"])
        print(
            {k: (r[k]["correct"], r[k]["total"]) for k in ("constant", "few", "pocket", "adaptive")},
            r["full_feature_calls_skipped"],
            r["changed_prediction"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    evaluate(a.source, a.out)
