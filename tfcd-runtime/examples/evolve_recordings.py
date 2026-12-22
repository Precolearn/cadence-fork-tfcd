"""Convert the UCI HAR archive to the public tfcd-evolve line protocol, without downloading data."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from tfcd.activity import LABELS
from tfcd.trace import ensure

HAR = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zip", type=Path)
    p.add_argument("phase", choices=("first", "next", "stream"))
    args = p.parse_args()
    with args.zip.open("rb") as f:
        ensure(hashlib.file_digest(f, "sha256").hexdigest() == HAR, "wrong archive")
    stream = args.phase == "stream"
    part = "test" if stream else "train"
    with ZipFile(args.zip) as outer, ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:

        def read(name):
            with z.open(f"UCI HAR Dataset/{part}/{name}_{part}.txt") as f:
                return np.loadtxt(f)

        signal = np.stack([read("Inertial Signals/total_acc_" + axis) for axis in "xyz"], axis=2)
        classes = read("y").astype(int) - 1
        people = read("subject").astype(int)
    ordered = sorted(set(people.tolist()))
    if stream:
        for i in range(6):
            offset = int(np.flatnonzero(classes == i)[0])
            for t, x in enumerate(signal[offset]):
                print(json.dumps(dict(stamp_ns=(i * 256 + t) * 20_000_000, g=x.tolist())))
    else:
        first = args.phase == "first"
        fit = ordered[:8] if first else ordered[8:16]
        evaluate = ordered[16:18] if first else ordered[18:]
        for panel, ids in (("fit", fit), ("review", evaluate)):
            for j in np.flatnonzero(np.isin(people, ids)):
                row = dict(
                    use=panel, group=int(people[j]), label=LABELS[classes[j]], g=signal[j].tolist()
                )
                print(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
